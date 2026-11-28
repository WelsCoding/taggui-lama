"""Tests for the `llama-server` option detection."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

TESTS_DIRECTORY = Path(__file__).resolve().parent
REPOSITORY_ROOT = TESTS_DIRECTORY.parent
sys.path.insert(0, str(REPOSITORY_ROOT / 'taggui'))
sys.path.insert(0, str(TESTS_DIRECTORY))

from fake_llama_server import (LEGACY_HELP_OUTPUT,  # noqa: E402
                               MODERN_HELP_OUTPUT, write_fake_server)

from auto_captioning.llama_capabilities import (  # noqa: E402
    ServerCapabilities, clear_capabilities_cache, get_server_capabilities,
    parse_help_output, split_option_line)


class ParseHelpOutputTest(unittest.TestCase):
    def setUp(self):
        self.help_options = parse_help_output(MODERN_HELP_OUTPUT)

    def test_finds_long_and_short_options(self):
        for option in ('--cors-origins', '--moe-cache-mib', '-c', '-fa',
                       '--spec-type', '--no-agent', '--kv-unified-per-slot',
                       '--image-max-tokens', '--model-draft', '-md'):
            self.assertIn(option, self.help_options.options)

    def test_detects_options_that_take_a_value(self):
        self.assertTrue(self.help_options.options['--cors-origins'])
        self.assertTrue(self.help_options.options['-fa'])
        self.assertTrue(self.help_options.options['--spec-type'])
        # Boolean options have no value hint.
        self.assertFalse(self.help_options.options['--no-agent'])
        self.assertFalse(self.help_options.options['--kv-unified'])
        self.assertFalse(self.help_options.options['-kvu'])

    def test_parses_aliases_with_padded_first_argument(self):
        # `-h,    --help, --usage` must be split after the padding of the
        # first alias and not inside the alias list.
        spec = split_option_line(
            '-h,    --help, --usage                  print usage and exit')
        # The padding between the aliases is kept, the description is not.
        self.assertEqual(spec, '-h,    --help, --usage')
        self.assertIn('--usage', parse_help_output(
            '-h,    --help, --usage    print usage and exit\n'
            '--model FNAME    model path\n' * 1).options)

    def test_splits_the_option_list_from_the_description(self):
        spec = split_option_line('--moe-cache-mib N    GPU cache size in MiB')
        self.assertEqual(spec, '--moe-cache-mib N')
        spec = split_option_line('--repack, -nr, --no-repack    whether')
        self.assertEqual(spec, '--repack, -nr, --no-repack')

    def test_handles_option_lists_without_a_description_column(self):
        line = ('--spec-type none,draft-simple,draft-mtp,ngram-mod  '
                'comma-separated list of types')
        spec = split_option_line(line)
        self.assertEqual(spec,
                         '--spec-type none,draft-simple,draft-mtp,ngram-mod')

    def test_reads_the_speculative_decoding_types(self):
        choices = self.help_options.get_choices('--spec-type')
        self.assertIn('draft-mtp', choices)
        self.assertIn('ngram-mod', choices)
        self.assertIn('draft-simple', choices)
        self.assertEqual(self.help_options.get_choices('--moe-cache-mib'),
                         set())

    def test_ignores_removed_options(self):
        # `--draft-max` is still printed in the help output of recent builds,
        # but passing it aborts llama-server.
        self.assertNotIn('--draft-max', self.help_options.options)
        self.assertIn('--spec-draft-n-max', self.help_options.options)

    def test_ignores_description_lines(self):
        self.assertNotIn('model', self.help_options.options)
        self.assertNotIn('(default:', self.help_options.options)

    def test_legacy_output_has_no_recent_options(self):
        legacy_options = parse_help_output(LEGACY_HELP_OUTPUT)
        self.assertIn('--model', legacy_options.options)
        self.assertNotIn('--cors-origins', legacy_options.options)
        self.assertNotIn('--spec-type', legacy_options.options)
        # Older builds have a boolean `--flash-attn`.
        self.assertFalse(legacy_options.options['--flash-attn'])


class ServerCapabilitiesTest(unittest.TestCase):
    def test_alias_resolution(self):
        capabilities = ServerCapabilities(
            binary_path='llama-server', is_available=True,
            options={'--model-draft': True})
        self.assertTrue(capabilities.supports('--spec-draft-model',
                                              '--model-draft'))
        self.assertEqual(capabilities.resolve('--spec-draft-model',
                                              '--model-draft'),
                         '--model-draft')
        self.assertIsNone(capabilities.resolve('--cors-origins'))

    def test_baseline_options_are_assumed_when_probing_fails(self):
        capabilities = ServerCapabilities(binary_path='llama-server',
                                          is_available=False,
                                          error='not executable')
        self.assertTrue(capabilities.supports('--model'))
        self.assertTrue(capabilities.supports('--ctx-size'))
        self.assertFalse(capabilities.supports('--cors-origins'))
        self.assertIn('not executable', capabilities.get_summary())

    def test_probes_a_binary_and_caches_the_result(self):
        clear_capabilities_cache()
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            counter_path = directory / 'probe-count.txt'
            binary_path = directory / 'llama-server'
            binary_path.write_text('#!/bin/sh\n'
                                   f'echo run >> {counter_path}\n'
                                   "cat <<'LLAMA_HELP_EOF'\n"
                                   f'{MODERN_HELP_OUTPUT}'
                                   'LLAMA_HELP_EOF\n')
            binary_path.chmod(0o755)
            capabilities = get_server_capabilities(str(binary_path))
            self.assertTrue(capabilities.is_available)
            self.assertTrue(capabilities.supports('--cors-origins'))
            get_server_capabilities(str(binary_path))
            self.assertEqual(counter_path.read_text().count('run'), 1)
        clear_capabilities_cache()

    def test_detects_the_legacy_layout(self):
        clear_capabilities_cache()
        with tempfile.TemporaryDirectory() as temporary_directory:
            binary_path = write_fake_server(Path(temporary_directory),
                                            LEGACY_HELP_OUTPUT)
            capabilities = get_server_capabilities(str(binary_path))
            self.assertTrue(capabilities.is_available)
            self.assertFalse(capabilities.supports('--cors-origins'))
            self.assertFalse(capabilities.takes_value('--flash-attn'))
        clear_capabilities_cache()

    def test_reports_a_missing_binary(self):
        capabilities = get_server_capabilities('/does/not/exist/llama-server')
        self.assertFalse(capabilities.is_available)
        self.assertFalse(capabilities.supports('--moe-cache-mib'))
        self.assertTrue(capabilities.supports('--model'))


if __name__ == '__main__':
    unittest.main()
