"""
Static checks for the Auto-Captioner settings form.

The GUI itself needs a display, so these tests inspect the source code
instead: every attribute that the form reads must also be created, and every
setting that the server reads must be written by the form.
"""
from __future__ import annotations

import ast
import sys
import unittest
from pathlib import Path

TESTS_DIRECTORY = Path(__file__).resolve().parent
REPOSITORY_ROOT = TESTS_DIRECTORY.parent
AUTO_CAPTIONER_PATH = (REPOSITORY_ROOT / 'taggui/widgets/auto_captioner.py')
sys.path.insert(0, str(REPOSITORY_ROOT / 'taggui'))


def get_class_node(module: ast.Module, name: str) -> ast.ClassDef:
    for node in module.body:
        if isinstance(node, ast.ClassDef) and node.name == name:
            return node
    raise AssertionError(f'Class {name} not found')


def get_attribute_names(nodes) -> set[str]:
    """All `self.<name>` attributes that are loaded in `nodes`."""
    names = set()
    for node in nodes:
        for child in ast.walk(node):
            if not isinstance(child, ast.Attribute):
                continue
            value = child.value
            if isinstance(value, ast.Name) and value.id == 'self':
                names.add(child.attr)
    return names


def get_called_method_names(nodes) -> set[str]:
    """All `self.<name>(...)` methods that are called in `nodes`."""
    names = set()
    for node in nodes:
        for child in ast.walk(node):
            if not isinstance(child, ast.Call):
                continue
            if isinstance(child.func, ast.Attribute):
                value = child.func.value
                if isinstance(value, ast.Name) and value.id == 'self':
                    names.add(child.func.attr)
    return names


def get_assigned_attribute_names(nodes) -> set[str]:
    """All `self.<name> = ...` attributes that are assigned in `nodes`."""
    names = set()
    for node in nodes:
        for child in ast.walk(node):
            if not isinstance(child, ast.Attribute):
                continue
            value = child.value
            if (isinstance(value, ast.Name) and value.id == 'self'
                    and isinstance(child.ctx, ast.Store)):
                names.add(child.attr)
    return names


class CaptionSettingsFormTest(unittest.TestCase):
    def setUp(self):
        self.module = ast.parse(AUTO_CAPTIONER_PATH.read_text())
        self.form = get_class_node(self.module, 'CaptionSettingsForm')
        methods = [node for node in self.form.body
                   if isinstance(node, ast.FunctionDef)]
        self.method_names = {method.name for method in methods}
        # Only the methods of the form are checked; `self.settings` is created
        # in `__init__`.
        self.assigned = get_assigned_attribute_names(methods)
        # Method calls are ignored: they include the methods that the form
        # inherits from `QVBoxLayout` (for example `addWidget`).
        self.loaded = (get_attribute_names(methods)
                       - get_called_method_names(methods))

    def test_every_attribute_that_is_read_is_created(self):
        missing = {name for name in self.loaded
                   if name not in self.assigned
                   and name not in self.method_names}
        self.assertEqual(missing, set())

    def test_the_form_provides_every_server_parameter(self):
        # The keys of the `server_parameters` dictionary literal.
        server_parameter_keys = set()
        for node in ast.walk(self.form):
            if not isinstance(node, ast.Dict):
                continue
            keys = [key.value for key in node.keys
                    if isinstance(key, ast.Constant)]
            if 'gpu_layers' in keys:
                server_parameter_keys = set(keys)
        self.assertTrue(server_parameter_keys, 'server_parameters not found')
        from auto_captioning.auto_tuning import OptimizationSettings
        expected = {field for field in
                    OptimizationSettings.__dataclass_fields__}
        # `auto_tune` and `context_size` are part of both dictionaries.
        self.assertTrue(expected <= server_parameter_keys,
                        expected - server_parameter_keys)
        # The keys that `LlamaCppServer` reads directly.
        required_keys = {'gpu_layers', 'context_size', 'port',
                         'startup_timeout', 'generation_timeout',
                         'additional_arguments'}
        self.assertTrue(required_keys <= server_parameter_keys,
                        required_keys - server_parameter_keys)

    def test_detection_label_is_updated_on_path_changes(self):
        source = AUTO_CAPTIONER_PATH.read_text()
        self.assertIn('currentTextChanged.connect(\n            '
                      'self.schedule_model_info_update)', source)
        self.assertIn('self.update_model_info()', source)


class CaptioningThreadTest(unittest.TestCase):
    def test_parallel_captioning_uses_the_server_setting(self):
        path = (REPOSITORY_ROOT
                / 'taggui/auto_captioning/captioning_thread.py')
        source = path.read_text()
        self.assertIn('server.parallel_requests', source)
        self.assertIn('executor.shutdown(wait=False, cancel_futures=True)',
                      source)

    def test_the_server_never_starts_a_web_ui_or_agent(self):
        path = REPOSITORY_ROOT / 'taggui/auto_captioning/llama_cpp_server.py'
        source = path.read_text()
        self.assertIn("'--host', '127.0.0.1'", source)
        self.assertIn('get_security_arguments(capabilities)', source)
        self.assertNotIn('0.0.0.0', source)


if __name__ == '__main__':
    unittest.main()
