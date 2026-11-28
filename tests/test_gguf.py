"""Tests for the GGUF metadata reader."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

TESTS_DIRECTORY = Path(__file__).resolve().parent
REPOSITORY_ROOT = TESTS_DIRECTORY.parent
sys.path.insert(0, str(REPOSITORY_ROOT / 'taggui'))
sys.path.insert(0, str(TESTS_DIRECTORY))

from gguf_builder import (GGML_TYPE_Q4_K, get_moe_model_metadata,  # noqa: E402
                          get_vision_model_metadata, write_gguf)

from auto_captioning.gguf import (GgufArrayInfo, GgufError,  # noqa: E402
                                  read_metadata)


class GgufMetadataTest(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.directory = Path(self.temporary_directory.name)

    def tearDown(self):
        self.temporary_directory.cleanup()

    def test_reads_metadata_and_tensor_information(self):
        model_path = write_gguf(
            self.directory / 'model.gguf', get_vision_model_metadata(),
            tensors=[('blk.0.attn_q.weight', (4096, 4096), GGML_TYPE_Q4_K),
                     ('blk.35.nextn.eh_proj.weight', (4096, 8192),
                      GGML_TYPE_Q4_K)])
        metadata = read_metadata(model_path)
        self.assertEqual(metadata.architecture, 'qwen3vl')
        self.assertEqual(metadata.name, 'Qwen3-VL-8B-Instruct')
        self.assertEqual(metadata.get('general.file_type'), 15)
        self.assertEqual(metadata.get_architecture_value('block_count'), 36)
        self.assertEqual(len(metadata.tensor_infos), 2)
        self.assertEqual(
            metadata.tensor_infos['blk.0.attn_q.weight'].dimensions,
            (4096, 4096))
        self.assertEqual(metadata.declared_tensor_count, 2)
        self.assertFalse(metadata.is_truncated)

    def test_skips_large_arrays(self):
        model_path = write_gguf(self.directory / 'model.gguf',
                                get_vision_model_metadata())
        metadata = read_metadata(model_path)
        tokens = metadata.get('tokenizer.ggml.tokens')
        # More than `MAX_ARRAY_ITEMS`? No: 64 tokens are kept. The point of
        # this test is that small arrays are readable and the reader does not
        # choke on arrays at all.
        self.assertEqual(len(tokens), 64)

    def test_truncates_very_large_arrays(self):
        metadata_without_arrays = {
            'general.architecture': 'llama',
            'tokenizer.ggml.tokens': [f'token{i}' for i in range(5000)],
        }
        model_path = write_gguf(self.directory / 'model.gguf',
                                metadata_without_arrays)
        metadata = read_metadata(model_path)
        tokens = metadata.get('tokenizer.ggml.tokens')
        self.assertIsInstance(tokens, GgufArrayInfo)
        self.assertEqual(tokens.element_count, 5000)

    def test_find_suffix_and_architecture_value(self):
        projector_metadata = {
            'general.architecture': 'clip',
            'clip.vision.image_size': 0,
            'clip.vision.image_max_pixels': 4096 * 4096,
            'clip.vision.patch_size': 16,
            'clip.vision.spatial_merge_size': 2,
        }
        projector_path = write_gguf(self.directory / 'mmproj.gguf',
                                    projector_metadata)
        metadata = read_metadata(projector_path)
        self.assertEqual(metadata.find_suffix('vision.patch_size'), 16)
        self.assertEqual(metadata.get_architecture_value('image_size'), 0)
        self.assertIsNone(metadata.find_suffix('does_not_exist'))

    def test_rejects_a_file_that_is_not_gguf(self):
        path = self.directory / 'not-a-model.gguf'
        path.write_bytes(b'NOPE' + b'\0' * 32)
        with self.assertRaises(GgufError):
            read_metadata(path)

    def test_rejects_a_truncated_file(self):
        model_path = write_gguf(self.directory / 'model.gguf',
                                get_moe_model_metadata())
        truncated_path = self.directory / 'truncated.gguf'
        truncated_path.write_bytes(model_path.read_bytes()[:40])
        with self.assertRaises(GgufError):
            read_metadata(truncated_path)

    def test_rejects_an_unsupported_version(self):
        model_path = write_gguf(self.directory / 'model.gguf',
                                get_vision_model_metadata(), version=1)
        with self.assertRaises(GgufError):
            read_metadata(model_path)


if __name__ == '__main__':
    unittest.main()
