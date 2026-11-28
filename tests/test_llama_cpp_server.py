"""Tests for the `llama-server` command line that TagGUI builds."""
from __future__ import annotations

import shlex
import sys
import tempfile
import types
import unittest
from unittest import mock
from pathlib import Path

TESTS_DIRECTORY = Path(__file__).resolve().parent
REPOSITORY_ROOT = TESTS_DIRECTORY.parent
sys.path.insert(0, str(REPOSITORY_ROOT / 'taggui'))
sys.path.insert(0, str(TESTS_DIRECTORY))


def import_llama_cpp_server():
    """
    Import the server module. Some of its dependencies import QtGui, which
    needs a display and OpenGL. Only a type annotation is needed here, so the
    image module is replaced by a stub. The test is skipped when PySide6 is not
    installed.
    """
    stub = types.ModuleType('utils.image')

    class Image:
        pass

    stub.Image = Image
    sys.modules.setdefault('utils.image', stub)
    try:
        from auto_captioning import llama_cpp_server
    except ImportError as error:  # pragma: no cover
        raise unittest.SkipTest(f'PySide6 is not usable: {error}')
    return llama_cpp_server


llama_cpp_server = import_llama_cpp_server()

from fake_llama_server import (LEGACY_HELP_OUTPUT,  # noqa: E402
                               MODERN_HELP_OUTPUT, write_fake_server)
from gguf_builder import (GGML_TYPE_Q4_K,  # noqa: E402
                          get_vision_model_metadata, write_gguf)


class LlamaCppServerArgumentsTest(unittest.TestCase):
    def setUp(self):
        from auto_captioning.llama_capabilities import clear_capabilities_cache
        clear_capabilities_cache()
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.directory = Path(self.temporary_directory.name)
        self.model_path = write_gguf(
            self.directory / 'model.gguf', get_vision_model_metadata(),
            tensors=[(f'blk.{i}.attn_q.weight', (4096, 4096), GGML_TYPE_Q4_K)
                     for i in range(4)])
        self.mmproj_path = write_gguf(self.directory / 'mmproj.gguf', {
            'general.architecture': 'clip',
            'clip.has_vision_encoder': True,
            'clip.vision.patch_size': 16,
            'clip.vision.spatial_merge_size': 2,
            'clip.vision.image_max_pixels': 1024 * 1024,
        })
        self.binary_path = write_fake_server(self.directory,
                                             MODERN_HELP_OUTPUT)

    def tearDown(self):
        self.temporary_directory.cleanup()

    def get_caption_settings(self, server_parameters: dict | None = None,
                             binary_path: Path | None = None) -> dict:
        parameters = {
            'gpu_layers': -1,
            'context_size': 0,
            'port': 0,
            'startup_timeout': 300,
            'generation_timeout': 600,
            'additional_arguments': '',
        }
        parameters.update(server_parameters or {})
        return {
            'llama_server_path': str(binary_path or self.binary_path),
            'model_path': str(self.model_path),
            'mmproj_path': str(self.mmproj_path),
            'model_family': 'Auto (template embedded in the GGUF)',
            'thinking_mode': 'Model default (auto)',
            'reasoning_effort': 'Model default',
            'prompt': 'Describe the image.',
            'caption_start': '',
            'caption_position': 'Insert after last tag',
            'remove_tag_separators': True,
            'bad_words': '',
            'generation_parameters': {
                'max_new_tokens': 256, 'temperature': 0, 'top_p': 1,
                'top_k': 40, 'min_p': 0.05, 'repeat_penalty': 1.1},
            'server_parameters': parameters,
        }

    def get_server(self, **kwargs):
        server = llama_cpp_server.LlamaCppServer(
            self.get_caption_settings(**kwargs))
        server.port = 12345
        return server

    def test_restricts_the_server_to_local_use(self):
        arguments = self.get_server().get_server_arguments()
        self.assertEqual(arguments[arguments.index('--host') + 1], '127.0.0.1')
        self.assertEqual(arguments[arguments.index('--cors-origins') + 1],
                         'localhost')
        self.assertIn('--no-cors-credentials', arguments)
        self.assertIn('--no-webui', arguments)
        self.assertNotIn('0.0.0.0', arguments)

    def test_does_not_pass_a_context_size_in_automatic_mode(self):
        arguments = self.get_server().get_server_arguments()
        self.assertNotIn('--ctx-size', arguments)
        self.assertIn('--fit-ctx', arguments)

    def test_passes_an_explicit_context_size(self):
        arguments = self.get_server(
            server_parameters={'context_size': 16384}).get_server_arguments()
        self.assertEqual(arguments[arguments.index('--ctx-size') + 1], '16384')

    def test_applies_the_image_token_budget(self):
        arguments = self.get_server(
            server_parameters={'image_max_tokens': 1024}).get_server_arguments()
        self.assertEqual(
            arguments[arguments.index('--image-max-tokens') + 1], '1024')
        self.assertEqual(arguments[arguments.index('--ubatch-size') + 1],
                         '2048')

    def test_user_arguments_come_last(self):
        arguments = self.get_server(server_parameters={
            'additional_arguments': '--flash-attn on --threads 8'}
        ).get_server_arguments()
        self.assertEqual(arguments[-4:],
                         ['--flash-attn', 'on', '--threads', '8'])

    def test_falls_back_to_the_baseline_for_a_legacy_binary(self):
        legacy_binary = write_fake_server(self.directory, LEGACY_HELP_OUTPUT,
                                          name='llama-server-legacy')
        server = self.get_server(binary_path=legacy_binary,
                                 server_parameters={'context_size': 8192})
        arguments = server.get_server_arguments()
        self.assertIn('--ctx-size', arguments)
        self.assertNotIn('--cors-origins', arguments)
        self.assertNotIn('--fit-ctx', arguments)
        self.assertFalse(server.capabilities.has_cors_options)

    def test_make_paths_are_validated(self):
        server = self.get_server(server_parameters={
            'speculative_decoding': 'Draft model (separate GGUF)',
            'draft_model_path': str(self.directory / 'missing-draft.gguf')})
        self.assertIn('draft model', server.get_error_message())

    def test_no_error_for_valid_settings(self):
        server = self.get_server(server_parameters={'image_max_tokens': 1024})
        self.assertIsNone(server.get_error_message())

    def test_prints_the_optimization_summary(self):
        server = self.get_server(server_parameters={'image_max_tokens': 512})
        with mock.patch('builtins.print') as mocked_print:
            server.print_optimization_summary()
        output = '\n'.join(str(call.args[0]) for call in mocked_print.call_args_list)
        self.assertIn('Qwen3-VL-8B', output)
        self.assertIn('Auto-tuning:', output)
        self.assertIn('512 tokens', output)

    def test_command_line_is_shell_safe(self):
        arguments = self.get_server(
            server_parameters={'additional_arguments': '--alias "a b"'}
        ).get_server_arguments()
        quoted = ' '.join(shlex.quote(argument) for argument in arguments)
        self.assertIn("--alias 'a b'", quoted)


if __name__ == '__main__':
    unittest.main()
