"""Tests for the automatic `llama-server` tuning."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

TESTS_DIRECTORY = Path(__file__).resolve().parent
REPOSITORY_ROOT = TESTS_DIRECTORY.parent
sys.path.insert(0, str(REPOSITORY_ROOT / 'taggui'))
sys.path.insert(0, str(TESTS_DIRECTORY))

from gguf_builder import (GGML_TYPE_F16, GGML_TYPE_Q4_K,  # noqa: E402
                          get_moe_model_metadata, get_vision_model_metadata,
                          write_gguf)
from fake_llama_server import MODERN_HELP_OUTPUT  # noqa: E402

from auto_captioning.auto_tuning import (  # noqa: E402
    GpuMemory, ModelInfo, OptimizationSettings, ProjectorInfo,
    build_optimization_plan, detect_model_info, detect_projector_info,
    get_detected_environment_summary, get_security_arguments)
from auto_captioning.llama_capabilities import (  # noqa: E402
    ServerCapabilities, parse_help_output)
from utils.enums import (FlashAttentionMode, KvCacheType,  # noqa: E402
                         MoEOffloadMode, SpeculativeDecoding)

MIB = 1024 * 1024


def get_modern_capabilities() -> ServerCapabilities:
    parsed = parse_help_output(MODERN_HELP_OUTPUT)
    return ServerCapabilities(binary_path='llama-server', is_available=True,
                              options=parsed.options,
                              value_hints=parsed.value_hints)


def get_legacy_capabilities() -> ServerCapabilities:
    return ServerCapabilities(binary_path='llama-server', is_available=False,
                              error='the --help output was not recognized')


def get_arguments(plan) -> list[str]:
    return plan.arguments


class DetectModelInfoTest(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.directory = Path(self.temporary_directory.name)

    def tearDown(self):
        self.temporary_directory.cleanup()

    def test_detects_a_dense_vision_model(self):
        model_path = write_gguf(
            self.directory / 'model.gguf', get_vision_model_metadata(),
            tensors=[(f'blk.{i}.attn_q.weight', (4096, 4096), GGML_TYPE_Q4_K)
                     for i in range(36)])
        model_info = detect_model_info(str(model_path))
        self.assertIsNone(model_info.error)
        self.assertEqual(model_info.architecture, 'qwen3vl')
        self.assertEqual(model_info.block_count, 36)
        self.assertFalse(model_info.is_moe)
        self.assertFalse(model_info.has_mtp_heads)
        self.assertTrue(model_info.has_chat_template)
        self.assertEqual(model_info.file_type, 'Q4_K_M')
        self.assertIn('Qwen3-VL-8B-Instruct', model_info.get_summary())

    def test_detects_a_moe_model(self):
        model_path = write_gguf(self.directory / 'moe.gguf',
                                get_moe_model_metadata())
        model_info = detect_model_info(str(model_path))
        self.assertTrue(model_info.is_moe)
        self.assertEqual(model_info.expert_count, 128)
        self.assertEqual(model_info.expert_used_count, 8)

    def test_detects_mtp_heads(self):
        model_path = write_gguf(
            self.directory / 'model.gguf', get_vision_model_metadata(),
            tensors=[('blk.0.attn_q.weight', (4096, 4096), GGML_TYPE_Q4_K),
                     ('blk.35.nextn.eh_proj.weight', (4096, 8192),
                      GGML_TYPE_F16)])
        model_info = detect_model_info(str(model_path))
        self.assertTrue(model_info.has_mtp_heads)

    def test_sums_the_size_of_split_model_files(self):
        metadata = get_moe_model_metadata()
        metadata['split.count'] = 2
        for shard_index in (1, 2):
            shard_path = write_gguf(
                self.directory / f'moe-0000{shard_index}-of-00002.gguf',
                metadata)
            # Pad the shards so that they have distinguishable sizes.
            shard_path.write_bytes(shard_path.read_bytes()
                                   + b'\0' * (1000 * shard_index))
        model_info = detect_model_info(
            str(self.directory / 'moe-00002-of-00002.gguf'))
        sizes = [path.stat().st_size for path in self.directory.glob('*.gguf')]
        self.assertEqual(model_info.file_size, sum(sizes))

    def test_reports_an_error_for_a_missing_file(self):
        model_info = detect_model_info(str(self.directory / 'missing.gguf'))
        self.assertIsNotNone(model_info.error)
        self.assertFalse(model_info.is_moe)

    def test_detects_a_dynamic_resolution_projector(self):
        projector_path = write_gguf(self.directory / 'mmproj.gguf', {
            'general.architecture': 'clip',
            'clip.has_vision_encoder': True,
            'clip.vision.image_size': 0,
            'clip.vision.patch_size': 16,
            'clip.vision.spatial_merge_size': 2,
            'clip.vision.image_min_pixels': 256 * 256,
            'clip.vision.image_max_pixels': 4096 * 4096,
        })
        projector_info = detect_projector_info(str(projector_path))
        self.assertIsNone(projector_info.error)
        self.assertTrue(projector_info.has_vision_encoder)
        self.assertTrue(projector_info.supports_dynamic_resolution)
        # 4096*4096 / (16*16 * 2*2) = 16384 tokens.
        self.assertEqual(projector_info.max_image_tokens, 16384)

    def test_detects_a_fixed_resolution_projector(self):
        projector_path = write_gguf(self.directory / 'mmproj.gguf', {
            'general.architecture': 'clip',
            'clip.has_vision_encoder': True,
            'clip.vision.image_size': 336,
            'clip.vision.patch_size': 14,
            'clip.vision.spatial_merge_size': 1,
        })
        projector_info = detect_projector_info(str(projector_path))
        self.assertEqual(projector_info.max_image_tokens, 24 * 24)
        self.assertFalse(projector_info.supports_dynamic_resolution)


class SecurityArgumentsTest(unittest.TestCase):
    def test_restricts_cors_on_a_modern_build(self):
        arguments = get_security_arguments(get_modern_capabilities())
        self.assertEqual(arguments[:2], ['--cors-origins', 'localhost'])
        self.assertIn('--no-cors-credentials', arguments)
        self.assertIn('--no-agent', arguments)
        self.assertIn('--no-ui-mcp-proxy', arguments)
        self.assertNotIn('*', arguments)

    def test_adds_nothing_for_a_build_without_cors_options(self):
        arguments = get_security_arguments(get_legacy_capabilities())
        self.assertEqual(arguments, [])


class OptimizationPlanTest(unittest.TestCase):
    def setUp(self):
        self.capabilities = get_modern_capabilities()
        self.model_info = ModelInfo(path='model.gguf', file_size=5 * 1024 * MIB,
                                    architecture='qwen3vl',
                                    name='Qwen3-VL-8B', block_count=36,
                                    context_length=262144, file_type='Q4_K_M',
                                    has_chat_template=True)
        self.projector_info = ProjectorInfo(path='mmproj.gguf',
                                            has_vision_encoder=True,
                                            max_image_tokens=16384)

    def build_plan(self, settings: OptimizationSettings | None = None,
                   model_info: ModelInfo | None = None,
                   projector_info: ProjectorInfo | None = None,
                   gpu_memory: GpuMemory | None = GpuMemory(
                       total_mib=24576, free_mib=22528, device_name='RTX 4090'),
                   capabilities: ServerCapabilities | None = None):
        return build_optimization_plan(
            settings or OptimizationSettings(),
            capabilities or self.capabilities,
            model_info or self.model_info,
            projector_info or self.projector_info,
            gpu_memory)

    def test_automatic_context_size_keeps_room_for_the_image(self):
        plan = self.build_plan()
        arguments = get_arguments(plan)
        self.assertNotIn('--ctx-size', arguments)
        self.assertIn('--fit-ctx', arguments)
        self.assertEqual(arguments[arguments.index('--fit-ctx') + 1], '8192')

    def test_explicit_context_size_is_passed(self):
        plan = self.build_plan(OptimizationSettings(context_size=32768))
        arguments = get_arguments(plan)
        self.assertEqual(arguments[arguments.index('--ctx-size') + 1], '32768')
        self.assertNotIn('--fit-ctx', arguments)

    def test_flash_attention_and_quantized_kv_cache(self):
        plan = self.build_plan(OptimizationSettings(
            flash_attention=FlashAttentionMode.ON.value,
            kv_cache_type=KvCacheType.Q8_0.value))
        arguments = get_arguments(plan)
        self.assertEqual(arguments[arguments.index('--flash-attn') + 1], 'on')
        self.assertEqual(arguments[arguments.index('--cache-type-k') + 1],
                         'q8_0')
        self.assertEqual(arguments[arguments.index('--cache-type-v') + 1],
                         'q8_0')

    def test_a_quantized_kv_cache_is_skipped_without_flash_attention(self):
        plan = self.build_plan(OptimizationSettings(
            flash_attention=FlashAttentionMode.OFF.value,
            kv_cache_type=KvCacheType.Q4_0.value))
        arguments = get_arguments(plan)
        self.assertNotIn('--cache-type-k', arguments)
        self.assertTrue(any('Flash Attention' in note for note in plan.notes))

    def test_image_token_budget_and_ubatch_size(self):
        plan = self.build_plan(OptimizationSettings(image_max_tokens=1024))
        arguments = get_arguments(plan)
        self.assertEqual(
            arguments[arguments.index('--image-max-tokens') + 1], '1024')
        # The physical batch must hold the image so that llama-server does not
        # cap the budget to half of it.
        self.assertEqual(arguments[arguments.index('--ubatch-size') + 1],
                         '2048')

    def test_image_token_budget_is_capped_to_the_projector_limit(self):
        plan = self.build_plan(OptimizationSettings(image_max_tokens=65536))
        arguments = get_arguments(plan)
        self.assertEqual(
            arguments[arguments.index('--image-max-tokens') + 1], '16384')

    def test_explicit_ubatch_size_is_kept(self):
        plan = self.build_plan(OptimizationSettings(image_max_tokens=1024,
                                                    ubatch_size=512))
        arguments = get_arguments(plan)
        self.assertEqual(arguments[arguments.index('--ubatch-size') + 1],
                         '512')

    def test_moe_cache_is_used_for_a_model_that_does_not_fit(self):
        model_info = ModelInfo(path='moe.gguf', file_size=140 * 1024 * MIB,
                               expert_count=128, expert_used_count=8)
        plan = self.build_plan(model_info=model_info)
        arguments = get_arguments(plan)
        self.assertEqual(arguments[arguments.index('--moe-cache-mib') + 1],
                         '512')
        self.assertTrue(any('does not fit' in note for note in plan.notes))

    def test_moe_cache_is_off_when_the_model_fits(self):
        model_info = ModelInfo(path='moe.gguf', file_size=1024 * MIB,
                               expert_count=8, expert_used_count=2)
        plan = self.build_plan(model_info=model_info)
        self.assertNotIn('--moe-cache-mib', get_arguments(plan))

    def test_moe_cache_can_be_disabled(self):
        model_info = ModelInfo(path='moe.gguf', file_size=140 * 1024 * MIB,
                               expert_count=128)
        plan = self.build_plan(OptimizationSettings(moe_cache_mib=0),
                               model_info=model_info)
        self.assertNotIn('--moe-cache-mib', get_arguments(plan))

    def test_moe_cache_can_be_set_explicitly(self):
        model_info = ModelInfo(path='moe.gguf', file_size=1024 * MIB,
                               expert_count=8)
        plan = self.build_plan(
            OptimizationSettings(moe_cache_mib=2048,
                                 moe_cache_cpu_share=0.5),
            model_info=model_info)
        arguments = get_arguments(plan)
        self.assertEqual(arguments[arguments.index('--moe-cache-mib') + 1],
                         '2048')
        self.assertEqual(
            arguments[arguments.index('--moe-cache-cpu-share') + 1], '0.50')

    def test_moe_placement_modes(self):
        model_info = ModelInfo(path='moe.gguf', file_size=1024 * MIB,
                               expert_count=8)
        plan = self.build_plan(
            OptimizationSettings(moe_offload_mode=MoEOffloadMode.CPU_ALL.value),
            model_info=model_info)
        self.assertIn('--cpu-moe', get_arguments(plan))
        plan = self.build_plan(
            OptimizationSettings(
                moe_offload_mode=MoEOffloadMode.CPU_FIRST_N.value,
                n_cpu_moe=12),
            model_info=model_info)
        arguments = get_arguments(plan)
        self.assertEqual(arguments[arguments.index('--n-cpu-moe') + 1], '12')

    def test_no_moe_arguments_for_a_dense_model(self):
        plan = self.build_plan(OptimizationSettings(moe_cache_mib=2048))
        self.assertNotIn('--moe-cache-mib', get_arguments(plan))

    def test_mtp_speculative_decoding_is_used_automatically(self):
        model_info = ModelInfo(path='model.gguf', file_size=5 * 1024 * MIB,
                               has_mtp_heads=True)
        plan = self.build_plan(model_info=model_info)
        arguments = get_arguments(plan)
        self.assertEqual(arguments[arguments.index('--spec-type') + 1],
                         'draft-mtp')
        self.assertNotIn('--spec-draft-model', arguments)

    def test_no_speculative_decoding_without_a_draft_model(self):
        plan = self.build_plan()
        self.assertNotIn('--spec-type', get_arguments(plan))

    def test_draft_model_speculative_decoding(self):
        plan = self.build_plan(OptimizationSettings(
            speculative_decoding=SpeculativeDecoding.DRAFT_MODEL.value,
            draft_model_path='/models/Qwen3-0.6B.gguf', draft_tokens=5))
        arguments = get_arguments(plan)
        self.assertEqual(arguments[arguments.index('--spec-draft-model') + 1],
                         '/models/Qwen3-0.6B.gguf')
        self.assertEqual(arguments[arguments.index('--spec-type') + 1],
                         'draft-simple')
        self.assertEqual(
            arguments[arguments.index('--spec-draft-n-max') + 1], '5')

    def test_draft_model_without_a_path_is_ignored(self):
        plan = self.build_plan(OptimizationSettings(
            speculative_decoding=SpeculativeDecoding.DRAFT_MODEL.value))
        self.assertNotIn('--spec-type', get_arguments(plan))
        self.assertTrue(any('No draft model' in note for note in plan.notes))

    def test_ngram_self_speculation(self):
        plan = self.build_plan(OptimizationSettings(
            speculative_decoding=SpeculativeDecoding.NGRAM.value,
            draft_tokens=24))
        arguments = get_arguments(plan)
        self.assertEqual(arguments[arguments.index('--spec-type') + 1],
                         'ngram-mod')
        self.assertEqual(
            arguments[arguments.index('--spec-ngram-mod-n-max') + 1], '24')
        self.assertEqual(
            arguments[arguments.index('--spec-ngram-mod-n-min') + 1], '24')

    def test_speculative_decoding_can_be_disabled(self):
        model_info = ModelInfo(path='model.gguf', has_mtp_heads=True)
        plan = self.build_plan(OptimizationSettings(
            speculative_decoding=SpeculativeDecoding.DISABLED.value),
            model_info=model_info)
        self.assertNotIn('--spec-type', get_arguments(plan))

    def test_parallel_requests_share_a_larger_context_pool(self):
        plan = self.build_plan(OptimizationSettings(context_size=8192,
                                                    parallel_requests=4))
        arguments = get_arguments(plan)
        self.assertEqual(arguments[arguments.index('--ctx-size') + 1], '32768')
        self.assertIn('--parallel', arguments)
        self.assertEqual(arguments[arguments.index('--parallel') + 1], '4')
        self.assertEqual(arguments[arguments.index('--kv-unified') + 1],
                         '--kv-unified-per-slot')
        self.assertEqual(
            arguments[arguments.index('--kv-unified-per-slot') + 1], '8192')

    def test_parallel_requests_without_unified_kv(self):
        capabilities = get_modern_capabilities()
        # Simulate a build that has no per-slot cap for the shared pool.
        del capabilities.options['--kv-unified-per-slot']
        plan = self.build_plan(OptimizationSettings(context_size=8192,
                                                    parallel_requests=2),
                               capabilities=capabilities)
        arguments = get_arguments(plan)
        self.assertEqual(arguments[arguments.index('--ctx-size') + 1], '8192')
        self.assertNotIn('--kv-unified', arguments)
        self.assertTrue(any('own KV cache' in note for note in plan.notes))

    def test_single_request_does_not_touch_the_kv_settings(self):
        plan = self.build_plan(OptimizationSettings(context_size=8192))
        arguments = get_arguments(plan)
        self.assertNotIn('--parallel', arguments)
        self.assertNotIn('--kv-unified-per-slot', arguments)

    def test_reasoning_budget(self):
        plan = self.build_plan(OptimizationSettings(reasoning_budget=0))
        arguments = get_arguments(plan)
        self.assertEqual(arguments[arguments.index('--reasoning-budget') + 1],
                         '0')
        self.assertTrue(any('immediately' in note for note in plan.notes))

    def test_legacy_build_only_gets_baseline_options(self):
        plan = self.build_plan(
            OptimizationSettings(context_size=8192, image_max_tokens=1024,
                                 speculative_decoding=(
                                     SpeculativeDecoding.NGRAM.value)),
            capabilities=get_legacy_capabilities())
        arguments = get_arguments(plan)
        self.assertIn('--ctx-size', arguments)
        for unsupported_option in ('--image-max-tokens', '--spec-type',
                                   '--ubatch-size', '--fit-ctx'):
            self.assertNotIn(unsupported_option, arguments)

    def test_capabilities_limit_the_speculative_types(self):
        capabilities = get_modern_capabilities()
        capabilities.value_hints['--spec-type'] = 'none,draft-simple'
        model_info = ModelInfo(path='model.gguf', has_mtp_heads=True)
        plan = self.build_plan(model_info=model_info,
                               capabilities=capabilities)
        self.assertNotIn('--spec-type', get_arguments(plan))

    def test_environment_summary_mentions_the_detected_properties(self):
        summary = get_detected_environment_summary(
            self.model_info, self.projector_info,
            GpuMemory(total_mib=24576, free_mib=22528, device_name='RTX 4090'))
        self.assertIn('Qwen3-VL-8B', summary)
        self.assertIn('16384 image tokens', summary)
        self.assertIn('RTX 4090', summary)


if __name__ == '__main__':
    unittest.main()
