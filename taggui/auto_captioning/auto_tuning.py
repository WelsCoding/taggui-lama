"""
Automatic tuning of the `llama-server` arguments for vision models.

TagGUI starts a `llama-server` process for every captioning run. This module
uses the GGUF metadata of the selected model, the metadata of the multimodal
projector, the free GPU memory and the options that the installed
`llama-server` binary supports to pick good server arguments:

- speculative decoding (built-in MTP heads, a separate draft model, or
  llama.cpp's model-free n-gram self-speculation),
- the GPU cache for Mixture-of-Experts weights that had to stay in system RAM
  (`--moe-cache-mib`), which avoids re-uploading hot experts over PCIe,
- the vision token budget and the physical batch size, which control how much
  of an image can be encoded in one batch,
- the KV cache type, Flash Attention and the reasoning token budget,
- parallel slots for captioning several images at once.

Every argument is only added if the installed `llama-server` binary supports
it, see `auto_captioning.llama_capabilities`. Nothing in this module imports
PySide6, so it can be unit tested without a Qt installation.
"""
from __future__ import annotations

import glob
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from auto_captioning.gguf import GgufError, read_metadata
from auto_captioning.llama_capabilities import ServerCapabilities
from utils.enums import (FlashAttentionMode, KvCacheType, MoEOffloadMode,
                         SpeculativeDecoding)

# llama.cpp file type values (`general.file_type`) and their labels. Taken from
# `enum llama_ftype` in include/llama.h.
FILE_TYPE_LABELS: dict[int, str] = {
    0: 'F32', 1: 'F16', 2: 'Q4_0', 3: 'Q4_1', 7: 'Q8_0', 8: 'Q5_0', 9: 'Q5_1',
    10: 'Q2_K', 11: 'Q3_K_S', 12: 'Q3_K_M', 13: 'Q3_K_L', 14: 'Q4_K_S',
    15: 'Q4_K_M', 16: 'Q5_K_S', 17: 'Q5_K_M', 18: 'Q6_K', 19: 'IQ2_XXS',
    20: 'IQ2_XS', 21: 'Q2_K_S', 22: 'IQ3_XS', 23: 'IQ3_XXS', 24: 'IQ1_S',
    25: 'IQ4_NL', 26: 'IQ3_S', 27: 'IQ3_M', 28: 'IQ2_S', 29: 'IQ2_M',
    30: 'IQ4_XS', 31: 'IQ1_M', 32: 'BF16', 36: 'Q4_0_8_8', 39: 'TQ1_0',
    40: 'TQ2_0', 41: 'MXFP4',
}

# The KV cache types that llama.cpp accepts for `--cache-type-k`/`-v`.
KV_CACHE_TYPE_ARGUMENTS = {
    KvCacheType.F16.value: 'f16',
    KvCacheType.Q8_0.value: 'q8_0',
    KvCacheType.Q4_0.value: 'q4_0',
}

# The minimum context size that the automatic memory fitting (`--fit`) may pick
# when the context size is left to llama.cpp. Vision models need a lot of
# context for the image tokens.
DEFAULT_AUTO_MIN_CONTEXT_SIZE = 8192
# The GPU cache for the experts of a partially offloaded MoE model is sized to
# this value in automatic mode. It is deliberately small: the cache competes
# with the dense layers for VRAM.
DEFAULT_AUTO_MOE_CACHE_MIB = 512
# The upper bound for the physical batch size that is derived from the image
# token budget. Larger micro-batches need noticeably more compute memory.
MAX_AUTO_UBATCH_SIZE = 4096

# Split GGUF files are named `<name>-00001-of-00004.gguf`.
_SPLIT_FILE_NAME_PATTERN = re.compile(r'-(\d{5})-of-(\d{5})$')


@dataclass
class ModelInfo:
    """Properties of a model GGUF file that are relevant for tuning."""
    path: str
    file_size: int = 0
    architecture: str = ''
    name: str = ''
    block_count: int = 0
    expert_count: int = 0
    expert_used_count: int = 0
    context_length: int = 0
    embedding_length: int = 0
    file_type: str = ''
    has_chat_template: bool = False
    has_mtp_heads: bool = False
    error: str | None = None

    @property
    def is_moe(self) -> bool:
        return self.expert_count > 1

    def get_summary(self) -> str:
        """
        A short human readable description, for example
        `qwen3vl - Qwen3-VL-8B (Q4_K_M, 36 layers)`.
        """
        if self.error is not None:
            return f'Could not read the model metadata: {self.error}'
        details = []
        if self.file_type:
            details.append(self.file_type)
        if self.block_count:
            details.append(f'{self.block_count} layers')
        if self.is_moe:
            experts = f'{self.expert_count} experts'
            if self.expert_used_count:
                experts += f', {self.expert_used_count} used per token'
            details.append(experts)
        if self.context_length:
            details.append(f'{self.context_length} token context')
        if self.has_mtp_heads:
            details.append('MTP heads')
        architecture = f' ({self.architecture})' if self.architecture else ''
        details_string = f" [{', '.join(details)}]" if details else ''
        return f'{self.name}{architecture}{details_string}'


@dataclass
class ProjectorInfo:
    """Properties of a multimodal projector (`mmproj`) GGUF file."""
    path: str
    file_size: int = 0
    architecture: str = ''
    has_vision_encoder: bool = False
    has_audio_encoder: bool = False
    image_size: int = 0
    patch_size: int = 0
    spatial_merge_size: int = 0
    max_image_tokens: int = 0
    min_image_tokens: int = 0
    error: str | None = None

    @property
    def supports_dynamic_resolution(self) -> bool:
        return self.max_image_tokens > 0 and self.image_size <= 0


@dataclass
class GpuMemory:
    """The total and free memory of the GPU with the most free memory."""
    total_mib: int
    free_mib: int
    device_name: str = ''

    def get_summary(self) -> str:
        return (f'{self.device_name or "GPU"}: {self.free_mib} MiB free of '
                f'{self.total_mib} MiB')


@dataclass
class OptimizationSettings:
    """
    The tuning related settings from the advanced Auto-Captioner settings.
    All fields have defaults so that settings files of older versions keep
    working.
    """
    auto_tune: bool = True
    context_size: int = 0
    flash_attention: str = FlashAttentionMode.AUTO.value
    kv_cache_type: str = KvCacheType.AUTO.value
    speculative_decoding: str = SpeculativeDecoding.AUTO.value
    draft_model_path: str = ''
    draft_tokens: int = 0
    moe_offload_mode: str = MoEOffloadMode.AUTO.value
    n_cpu_moe: int = 0
    moe_cache_mib: int = -1
    moe_cache_cpu_share: float = 0.0
    image_max_tokens: int = 0
    ubatch_size: int = 0
    parallel_requests: int = 1
    reasoning_budget: int = -1

    @classmethod
    def from_server_parameters(cls,
                               server_parameters: dict) -> OptimizationSettings:
        """
        Build the settings from the `server_parameters` dictionary that the
        Auto-Captioner pane passes to `LlamaCppServer`.
        """
        defaults = cls()
        return cls(
            auto_tune=bool(server_parameters.get('auto_tune',
                                                 defaults.auto_tune)),
            context_size=int(server_parameters.get('context_size',
                                                   defaults.context_size)),
            flash_attention=str(server_parameters.get(
                'flash_attention', defaults.flash_attention)),
            kv_cache_type=str(server_parameters.get(
                'kv_cache_type', defaults.kv_cache_type)),
            speculative_decoding=str(server_parameters.get(
                'speculative_decoding', defaults.speculative_decoding)),
            draft_model_path=str(server_parameters.get(
                'draft_model_path', defaults.draft_model_path)),
            draft_tokens=int(server_parameters.get('draft_tokens',
                                                   defaults.draft_tokens)),
            moe_offload_mode=str(server_parameters.get(
                'moe_offload_mode', defaults.moe_offload_mode)),
            n_cpu_moe=int(server_parameters.get('n_cpu_moe',
                                                defaults.n_cpu_moe)),
            moe_cache_mib=int(server_parameters.get('moe_cache_mib',
                                                    defaults.moe_cache_mib)),
            moe_cache_cpu_share=float(server_parameters.get(
                'moe_cache_cpu_share', defaults.moe_cache_cpu_share)),
            image_max_tokens=int(server_parameters.get(
                'image_max_tokens', defaults.image_max_tokens)),
            ubatch_size=int(server_parameters.get('ubatch_size',
                                                  defaults.ubatch_size)),
            parallel_requests=max(1, int(server_parameters.get(
                'parallel_requests', defaults.parallel_requests))),
            reasoning_budget=int(server_parameters.get(
                'reasoning_budget', defaults.reasoning_budget)),
        )


@dataclass
class OptimizationPlan:
    """The arguments that were derived from the model and the settings."""
    arguments: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def extend(self, arguments: list[str]):
        self.arguments.extend(arguments)

    def note(self, message: str):
        self.notes.append(message)


def get_total_file_size(model_path: str, file_size: int,
                        split_count: int) -> int:
    """
    Get the combined size of all shards of a split model. Large
    Mixture-of-Experts models are often distributed over several files, and the
    shards that are next to the selected one belong to the same model.
    """
    path = Path(model_path)
    match = _SPLIT_FILE_NAME_PATTERN.search(path.stem)
    if split_count <= 1 or match is None:
        return file_size
    prefix = path.stem[:match.start()]
    shard_glob = f'{glob.escape(prefix)}-*-of-{match.group(2)}.gguf'
    total_size = sum(shard.stat().st_size
                     for shard in path.parent.glob(shard_glob))
    return total_size or file_size


def detect_model_info(model_path: str) -> ModelInfo:
    """Read the metadata of a model GGUF file."""
    if not model_path:
        return ModelInfo(path=model_path, error='no model path is set')
    try:
        gguf = read_metadata(model_path)
    except (GgufError, OSError) as error:
        return ModelInfo(path=model_path, error=str(error))

    def get_int(name: str) -> int:
        value = gguf.get_architecture_value(name)
        return int(value) if isinstance(value, (int, float)) else 0

    file_type_value = gguf.get('general.file_type')
    file_type = ''
    if isinstance(file_type_value, int):
        file_type = FILE_TYPE_LABELS.get(file_type_value, '')
    chat_template = gguf.get('tokenizer.chat_template')
    # Models with built-in multi token prediction heads (for example the
    # Qwen3.5 and Step 3.5 families) carry `nextn` tensors that llama.cpp can
    # use for self-speculative decoding via `--spec-type draft-mtp`.
    has_mtp_heads = any('nextn' in tensor_name.split('.')
                        for tensor_name in gguf.tensor_infos)
    split_count = gguf.get('split.count')
    file_size = get_total_file_size(
        model_path, gguf.file_size,
        int(split_count) if isinstance(split_count, int) else 1)
    return ModelInfo(
        path=model_path,
        file_size=file_size,
        architecture=gguf.architecture,
        name=gguf.name,
        block_count=get_int('block_count'),
        expert_count=get_int('expert_count'),
        expert_used_count=get_int('expert_used_count'),
        context_length=get_int('context_length'),
        embedding_length=get_int('embedding_length'),
        file_type=file_type,
        has_chat_template=isinstance(chat_template, str)
        and bool(chat_template.strip()),
        has_mtp_heads=has_mtp_heads,
    )


def detect_projector_info(mmproj_path: str) -> ProjectorInfo:
    """Read the metadata of a multimodal projector GGUF file."""
    if not mmproj_path:
        return ProjectorInfo(path=mmproj_path, error='no mmproj path is set')
    try:
        gguf = read_metadata(mmproj_path)
    except (GgufError, OSError) as error:
        return ProjectorInfo(path=mmproj_path, error=str(error))

    def get_int(suffix: str) -> int:
        value = gguf.find_suffix(suffix)
        return int(value) if isinstance(value, (int, float)) else 0

    image_size = get_int('vision.image_size')
    patch_size = get_int('vision.patch_size')
    spatial_merge_size = get_int('vision.spatial_merge_size') or 1
    image_max_pixels = get_int('vision.image_max_pixels')
    image_min_pixels = get_int('vision.image_min_pixels')
    patch_area = (patch_size * patch_size
                  * spatial_merge_size * spatial_merge_size)

    def pixels_to_tokens(pixels: int) -> int:
        if pixels <= 0 or patch_area <= 0:
            return 0
        return pixels // patch_area

    has_vision_encoder = bool(gguf.find_suffix('has_vision_encoder'))
    has_audio_encoder = bool(gguf.find_suffix('has_audio_encoder'))
    max_image_tokens = pixels_to_tokens(image_max_pixels)
    if not max_image_tokens and image_size and patch_area:
        # A fixed resolution projector always uses the same number of tokens.
        tokens_per_side = image_size // patch_size // spatial_merge_size
        max_image_tokens = tokens_per_side ** 2
    return ProjectorInfo(
        path=mmproj_path,
        file_size=gguf.file_size,
        architecture=gguf.architecture,
        has_vision_encoder=has_vision_encoder,
        has_audio_encoder=has_audio_encoder,
        image_size=image_size,
        patch_size=patch_size,
        spatial_merge_size=spatial_merge_size,
        max_image_tokens=max_image_tokens,
        min_image_tokens=pixels_to_tokens(image_min_pixels),
    )


_gpu_memory_cache: GpuMemory | None = None
_gpu_memory_was_detected = False


def detect_gpu_memory() -> GpuMemory | None:
    """
    Get the free and total memory of the GPU with the most free memory via
    `nvidia-smi`. Returns `None` if no NVIDIA GPU is available. The result is
    cached for the lifetime of the process.
    """
    global _gpu_memory_cache, _gpu_memory_was_detected
    if _gpu_memory_was_detected:
        return _gpu_memory_cache
    _gpu_memory_was_detected = True
    nvidia_smi_path = shutil.which('nvidia-smi')
    if nvidia_smi_path is None:
        return None
    try:
        result = subprocess.run(
            [nvidia_smi_path,
             '--query-gpu=name,memory.total,memory.free',
             '--format=csv,noheader,nounits'],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            text=True, errors='replace', timeout=10, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    best: GpuMemory | None = None
    for line in (result.stdout or '').splitlines():
        parts = [part.strip() for part in line.split(',')]
        if len(parts) < 3:
            continue
        try:
            total_mib = int(float(parts[1]))
            free_mib = int(float(parts[2]))
        except ValueError:
            continue
        if best is None or free_mib > best.free_mib:
            best = GpuMemory(total_mib=total_mib, free_mib=free_mib,
                             device_name=parts[0])
    _gpu_memory_cache = best
    return best


def reset_gpu_memory_cache():
    """Forget the cached GPU memory, for example for a new captioning run."""
    global _gpu_memory_cache, _gpu_memory_was_detected
    _gpu_memory_cache = None
    _gpu_memory_was_detected = False


def get_security_arguments(capabilities: ServerCapabilities) -> list[str]:
    """
    Arguments that restrict `llama-server` to local use. TagGUI only ever
    talks to the server over the loopback interface, so cross-origin browser
    requests can be refused completely.

    `--cors-origins localhost` is the special value of llama.cpp that disables
    the `Access-Control-Allow-Origin` header and rejects every cross-origin
    request while still allowing requests without an `Origin` header (which is
    what TagGUI sends). See
    https://github.com/ggml-org/llama.cpp/pull/25655
    """
    arguments = []
    if capabilities.supports('--cors-origins'):
        arguments += ['--cors-origins', 'localhost']
    if capabilities.supports('--no-cors-credentials'):
        arguments += ['--no-cors-credentials']
    # Defence in depth: these features are opt-in in llama.cpp, but an old
    # build or an argument in `Additional server arguments` must not be able
    # to expose file access to a web page.
    if capabilities.supports('--no-agent'):
        arguments.append('--no-agent')
    if capabilities.supports('--no-ui-mcp-proxy'):
        arguments.append('--no-ui-mcp-proxy')
    return arguments


def _add_option(plan: OptimizationPlan, capabilities: ServerCapabilities,
                names: tuple[str, ...], *values: str) -> bool:
    """
    Add an option with its values to the plan if the binary supports it. Also
    supports binaries whose version of the option does not take a value.
    """
    name = capabilities.resolve(*names)
    if name is None:
        plan.note(f'Skipping {names[0]}: not supported by this llama-server '
                  f'build.')
        return False
    if values and not capabilities.takes_value(name):
        plan.extend([name])
        return True
    plan.extend([name, *values])
    return True


def _get_speculative_type_choices(
        capabilities: ServerCapabilities) -> set[str] | None:
    """
    Get the speculative decoding types that the binary accepts for
    `--spec-type`, or `None` if they cannot be determined.
    """
    choices = capabilities.get_choices('--spec-type')
    return choices or None


def _plan_speculative_decoding(settings: OptimizationSettings,
                               capabilities: ServerCapabilities,
                               model_info: ModelInfo,
                               plan: OptimizationPlan):
    """
    Add the arguments for speculative decoding.

    llama.cpp supports several flavours:

    - `draft-mtp`: uses the multi token prediction heads that are part of the
      target model, no second model is needed.
    - `draft-simple`: a small separate draft model (`--spec-draft-model`).
    - `ngram-simple`, `ngram-map-k`, `ngram-map-k4v`, `ngram-mod`,
      `ngram-cache`: self-speculation that drafts from n-grams of the prompt
      and the text generated so far, also without a second model. This is a
      good fit for tag lists, which repeat a lot of common phrases.
    """
    mode = settings.speculative_decoding
    if mode == SpeculativeDecoding.DISABLED.value:
        return
    supported_types = _get_speculative_type_choices(capabilities)
    if not capabilities.supports('--spec-type'):
        plan.note('Speculative decoding is not supported by this '
                  'llama-server build (no --spec-type option).')
        return

    def type_is_supported(spec_type: str) -> bool:
        return supported_types is None or spec_type in supported_types

    draft_model_path = settings.draft_model_path.strip()
    spec_type = ''
    if mode == SpeculativeDecoding.AUTO.value:
        if model_info.has_mtp_heads and type_is_supported('draft-mtp'):
            spec_type = 'draft-mtp'
            plan.note('The model contains MTP heads, using self-speculative '
                      'decoding via --spec-type draft-mtp.')
        elif draft_model_path and type_is_supported('draft-simple'):
            spec_type = 'draft-simple'
            plan.note('Using the selected draft model for speculative '
                      'decoding.')
    elif mode == SpeculativeDecoding.MTP.value:
        if model_info.has_mtp_heads:
            spec_type = 'draft-mtp'
        else:
            plan.note('The selected model does not contain MTP heads; '
                      'speculative decoding stays disabled.')
    elif mode == SpeculativeDecoding.DRAFT_MODEL.value:
        if draft_model_path:
            spec_type = 'draft-simple'
        else:
            plan.note('No draft model is selected; speculative decoding stays '
                      'disabled.')
    elif mode == SpeculativeDecoding.NGRAM.value:
        for candidate in ('ngram-mod', 'ngram-map-k4v', 'ngram-map-k',
                          'ngram-simple'):
            if type_is_supported(candidate):
                spec_type = candidate
                break
        if not spec_type:
            plan.note('N-gram self-speculation is not supported by this '
                      'llama-server build.')

    if not spec_type:
        return
    if spec_type == 'draft-simple' and draft_model_path:
        draft_option = capabilities.resolve('--spec-draft-model',
                                            '--model-draft', '-md')
        if draft_option is None:
            plan.note('The selected llama-server build does not support a '
                      'draft model; speculative decoding stays disabled.')
            return
        plan.extend([draft_option, draft_model_path])

    _add_option(plan, capabilities, ('--spec-type',), spec_type)

    if settings.draft_tokens > 0:
        if spec_type == 'ngram-mod':
            draft_tokens = settings.draft_tokens
            if _add_option(plan, capabilities, ('--spec-ngram-mod-n-max',),
                           str(draft_tokens)):
                # The minimum must not be larger than the maximum.
                _add_option(plan, capabilities, ('--spec-ngram-mod-n-min',),
                            str(min(draft_tokens, 48)))
        else:
            _add_option(plan, capabilities, ('--spec-draft-n-max',
                                             '--draft-max'),
                        str(settings.draft_tokens))


def _plan_moe(settings: OptimizationSettings,
              capabilities: ServerCapabilities, model_info: ModelInfo,
              gpu_memory: GpuMemory | None, plan: OptimizationPlan):
    """
    Add the arguments that control how the expert weights of a
    Mixture-of-Experts model are placed.

    llama.cpp's automatic fitting (`--fit`, enabled by default) already keeps
    the model usable when it is larger than the VRAM, but it does not use the
    GPU cache for the experts that stay in system memory. That cache makes
    decoding faster because the experts that a prompt actually uses do not have
    to be uploaded over PCIe for every token.
    """
    if not model_info.is_moe:
        return
    if settings.moe_offload_mode == MoEOffloadMode.CPU_ALL.value:
        _add_option(plan, capabilities, ('--cpu-moe', '-cmoe'))
    elif settings.moe_offload_mode == MoEOffloadMode.CPU_FIRST_N.value:
        layer_count = max(1, settings.n_cpu_moe)
        _add_option(plan, capabilities, ('--n-cpu-moe', '-ncmoe'),
                    str(layer_count))

    if not capabilities.supports('--moe-cache-mib'):
        if settings.moe_cache_mib != 0:
            plan.note('The MoE expert cache (--moe-cache-mib) is not '
                      'supported by this llama-server build.')
        return

    moe_cache_mib = settings.moe_cache_mib
    if moe_cache_mib < 0:
        # Automatic: only use the cache when the expert weights cannot be kept
        # in the VRAM, because otherwise every expert is already on the GPU.
        model_fits = (gpu_memory is not None
                      and model_info.file_size <= gpu_memory.free_mib << 20)
        if not settings.auto_tune or model_fits:
            return
        moe_cache_mib = DEFAULT_AUTO_MOE_CACHE_MIB
        plan.note(f'MoE model with {model_info.expert_count} experts does not '
                  f'fit into the VRAM completely, reserving '
                  f'{moe_cache_mib} MiB of VRAM as a cache for the experts '
                  f'that stay in system memory (--moe-cache-mib).')
    if moe_cache_mib <= 0:
        return
    _add_option(plan, capabilities, ('--moe-cache-mib',), str(moe_cache_mib))
    if settings.moe_cache_cpu_share > 0:
        _add_option(plan, capabilities, ('--moe-cache-cpu-share',),
                    f'{settings.moe_cache_cpu_share:.2f}')


def _plan_vision(settings: OptimizationSettings,
                 capabilities: ServerCapabilities,
                 projector_info: ProjectorInfo, plan: OptimizationPlan):
    """
    Add the arguments that control how images are turned into tokens.

    Vision models with dynamic resolution can spend thousands of tokens on a
    single image. `--image-max-tokens` caps that budget, which is the most
    effective way to speed up captioning: the image tokens have to be processed
    by the language model before the first output token.
    """
    if settings.ubatch_size > 0:
        _add_option(plan, capabilities, ('--ubatch-size', '-ub'),
                    str(settings.ubatch_size))
    image_max_tokens = settings.image_max_tokens
    if image_max_tokens <= 0:
        return
    if projector_info.max_image_tokens and (image_max_tokens
                                            > projector_info.max_image_tokens):
        plan.note(f'The projector uses at most '
                  f'{projector_info.max_image_tokens} tokens per image; '
                  f'--image-max-tokens is capped to that value.')
        image_max_tokens = projector_info.max_image_tokens
    if not _add_option(plan, capabilities, ('--image-max-tokens',),
                       str(image_max_tokens)):
        return
    plan.note(f'Limiting every image to {image_max_tokens} tokens.')
    # Models with non-causal image attention have to encode the whole image in
    # one physical batch; llama-server caps the image token budget to half of
    # `--ubatch-size` for those models. Size the batch so that the requested
    # budget is actually usable.
    if settings.ubatch_size > 0:
        return
    if not settings.auto_tune or not capabilities.supports('--ubatch-size'):
        return
    ubatch_size = min(MAX_AUTO_UBATCH_SIZE, max(512, 2 * image_max_tokens))
    _add_option(plan, capabilities, ('--ubatch-size', '-ub'), str(ubatch_size))


def _plan_kv_cache_and_flash_attention(
        settings: OptimizationSettings, capabilities: ServerCapabilities,
        plan: OptimizationPlan):
    flash_attention_mode = settings.flash_attention
    if flash_attention_mode == FlashAttentionMode.ON.value:
        _add_option(plan, capabilities, ('--flash-attn', '-fa'), 'on')
    elif flash_attention_mode == FlashAttentionMode.OFF.value:
        _add_option(plan, capabilities, ('--flash-attn', '-fa'), 'off')

    kv_cache_type = settings.kv_cache_type
    if kv_cache_type == KvCacheType.AUTO.value:
        return
    kv_cache_argument = KV_CACHE_TYPE_ARGUMENTS.get(kv_cache_type)
    if kv_cache_argument is None:
        return
    if flash_attention_mode == FlashAttentionMode.OFF.value:
        plan.note('A quantized KV cache requires Flash Attention; the KV '
                  'cache type is left at the default.')
        return
    if not _add_option(plan, capabilities, ('--cache-type-k', '-ctk'),
                       kv_cache_argument):
        return
    _add_option(plan, capabilities, ('--cache-type-v', '-ctv'),
                kv_cache_argument)


def _plan_context_size(settings: OptimizationSettings,
                       capabilities: ServerCapabilities,
                       plan: OptimizationPlan):
    """
    Add the context size related arguments. A context size of 0 means that the
    context is taken from the model and that llama.cpp's memory fitting may
    shrink it so that the model fits into the VRAM (this is why `--ctx-size 0`
    is not passed: an explicit 0 disables the shrinking).
    """
    parallel_requests = settings.parallel_requests
    if settings.context_size > 0:
        if parallel_requests > 1 and capabilities.supports(
                '--kv-unified') and capabilities.supports(
                    '--kv-unified-per-slot'):
            # All slots share one KV cache pool. Size the pool so that every
            # slot can use the configured context size, and cap the slots so
            # that a single request cannot take the whole pool.
            total_context_size = settings.context_size * parallel_requests
            _add_option(plan, capabilities, ('--ctx-size', '-c'),
                        str(total_context_size))
            _add_option(plan, capabilities, ('--kv-unified', '-kvu'))
            _add_option(plan, capabilities, ('--kv-unified-per-slot',),
                        str(settings.context_size))
            plan.note(f'The context size is the shared KV pool of '
                      f'{parallel_requests} parallel requests; every request '
                      f'can use up to {settings.context_size} tokens.')
        else:
            _add_option(plan, capabilities, ('--ctx-size', '-c'),
                        str(settings.context_size))
            if parallel_requests > 1:
                plan.note('Every parallel request gets its own KV cache with '
                          'the configured context size, so the KV cache '
                          'memory grows with the number of requests.')
        return
    if not settings.auto_tune:
        return
    # Let llama.cpp choose the context size, but make sure that the automatic
    # fitting keeps enough context for the image tokens.
    minimum_context_size = DEFAULT_AUTO_MIN_CONTEXT_SIZE
    if settings.image_max_tokens > 0:
        minimum_context_size = max(minimum_context_size,
                                   2 * settings.image_max_tokens)
    if capabilities.supports('--fit-ctx'):
        _add_option(plan, capabilities, ('--fit-ctx',),
                    str(minimum_context_size))
        plan.note(f'The context size is chosen automatically; at least '
                  f'{minimum_context_size} tokens are kept for the image and '
                  f'the prompt (--fit-ctx).')
    else:
        plan.note('The context size is taken from the model and fitted to the '
                  'available VRAM by llama-server.')


def _plan_parallel_slots(settings: OptimizationSettings,
                         capabilities: ServerCapabilities,
                         plan: OptimizationPlan):
    if settings.parallel_requests <= 1:
        return
    if not _add_option(plan, capabilities, ('--parallel', '-np'),
                       str(settings.parallel_requests)):
        return
    plan.note(f'{settings.parallel_requests} images are captioned in '
              f'parallel; the KV cache grows by the same factor.')


def _plan_reasoning_budget(settings: OptimizationSettings,
                           capabilities: ServerCapabilities,
                           plan: OptimizationPlan):
    if settings.reasoning_budget < 0:
        return
    if _add_option(plan, capabilities, ('--reasoning-budget',),
                   str(settings.reasoning_budget)):
        if settings.reasoning_budget == 0:
            plan.note('Thinking is ended immediately, no reasoning tokens are '
                      'generated.')
        else:
            plan.note(f'Thinking is limited to '
                      f'{settings.reasoning_budget} tokens.')


def build_optimization_plan(
        settings: OptimizationSettings,
        capabilities: ServerCapabilities,
        model_info: ModelInfo,
        projector_info: ProjectorInfo,
        gpu_memory: GpuMemory | None = None) -> OptimizationPlan:
    """
    Build the list of `llama-server` arguments that optimize vision inference
    for the given model on the current machine.
    """
    plan = OptimizationPlan()
    _plan_context_size(settings, capabilities, plan)
    _plan_kv_cache_and_flash_attention(settings, capabilities, plan)
    _plan_vision(settings, capabilities, projector_info, plan)
    _plan_moe(settings, capabilities, model_info, gpu_memory, plan)
    _plan_speculative_decoding(settings, capabilities, model_info, plan)
    _plan_parallel_slots(settings, capabilities, plan)
    _plan_reasoning_budget(settings, capabilities, plan)
    return plan


def get_detected_environment_summary(model_info: ModelInfo,
                                     projector_info: ProjectorInfo,
                                     gpu_memory: GpuMemory | None) -> str:
    """A short description of the detected model and hardware."""
    parts = [f'Model: {model_info.get_summary()}']
    if projector_info.error is None:
        projector = Path(projector_info.path).name
        if projector_info.max_image_tokens:
            projector += (f' (up to {projector_info.max_image_tokens} image '
                          f'tokens)')
        parts.append(f'Projector: {projector}')
    if gpu_memory is not None:
        parts.append(f'GPU: {gpu_memory.get_summary()}')
    return ' | '.join(parts)
