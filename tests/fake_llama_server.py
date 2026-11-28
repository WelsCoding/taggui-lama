"""A realistically formatted `llama-server --help` excerpt and helpers.

The layout follows llama.cpp's `common_arg::to_string()`:

- the first alias is padded to a width of 7 characters,
- the remaining aliases follow, separated by `, `,
- the value hint follows the aliases,
- the description is padded to column 40 (options whose argument list is
  longer than that print the description on the next line instead).
"""
from __future__ import annotations

from pathlib import Path

# Options of a recent llama.cpp build (commit 3cadf644) that TagGUI uses.
MODERN_HELP_OUTPUT = """----- common params -----

-h,    --help, --usage                  print usage and exit
--version                            show version and build info
-m,    --model FNAME                 model path to load (default: models/7B/ggml-model-f16.gguf)
-mmu,  --mmproj-url URL               URL to a multimodal projector file
-mm,   --mmproj FILE                 path to a multimodal projector file
--host HOST                          ip address to listen (default: 127.0.0.1)
--port PORT                          port to listen (default: 8080)
-c, --ctx-size N                     size of the prompt context (default: 0,
                                     0 = loaded from model)
-fa, --flash-attn [on|off|auto]      set Flash Attention use ('on', 'off', or
                                     'auto', default: 'auto')
-b, --batch-size N                   logical maximum batch size (default: 2048)
-ub, --ubatch-size N                 physical maximum batch size (default: 512)
-np, --parallel N                    number of slots (default: 1)
-ngl, --gpu-layers, --n-gpu-layers N max. number of layers to store in VRAM
-ctk, --cache-type-k TYPE            KV cache data type for K
-ctv, --cache-type-v TYPE            KV cache data type for V
-kvo, --kv-offload                   whether to enable KV cache offloading
--repack, -nr, --no-repack           whether to enable weight repacking
-lm, --load-mode MODE                model loading mode (default: auto)
-ncmoe, --n-cpu-moe N                keep the Mixture of Experts (MoE) weights
                                     of the first N layers in the CPU
-cmoe, --cpu-moe                     keep all Mixture of Experts (MoE) weights
                                     in the CPU
--moe-cache-mib N                    GPU cache size in MiB for the MoE experts
                                     kept in the CPU (default: 0, disabled)
--moe-cache-cpu-share F              share of the MoE cache misses computed on
                                     the CPU (default: 0.00)
-fit, --fit [on|off]                 whether to adjust unset arguments to fit
-fitt, --fit-target MiB0,MiB1        target margin per device for --fit
-fitc, --fit-ctx N                   minimum ctx size that can be set by --fit
--swa-full                           use full-size SWA cache
-cram, --cache-ram N                 set the maximum cache size in MiB
-kvu, --kv-unified                   use single unified KV buffer shared across
                                     all sequences
--kv-unified-per-slot N              context limit per parallel slot
--image-min-tokens N                 minimum number of tokens each image can
                                     take (default: read from model)
--image-max-tokens N                 maximum number of tokens each image can
                                     take (default: read from model)
--mtmd-batch-max-tokens N            maximum number of image tokens per batch
--mmproj-offload                     whether to enable GPU offloading for
                                     multimodal projector (default: enabled)
--cache-reuse N                      min chunk size to attempt reusing from the
                                     cache
--cors-origins ORIGINS               comma-separated list of allowed origins
                                     for CORS (default: *)
--cors-methods METHODS               comma-separated list of allowed methods
                                     for CORS
--cors-headers HEADERS               comma-separated list of allowed headers
                                     for CORS
--cors-credentials                   whether to allow credentials for CORS
--no-cors-credentials                whether to allow credentials for CORS
--api-key KEY                        API key to use for authentication
--no-webui, --no-ui                  whether to enable the Web UI
--ui-mcp-proxy, --webui-mcp-proxy    experimental: whether to enable MCP CORS
                                     proxy
--no-ui-mcp-proxy, --no-webui-mcp-proxy  experimental: whether to enable MCP
                                     CORS proxy
--agent, -ag                         enable the agent (default: disabled)
-no-ag, --no-agent                   enable the agent (default: disabled)
--jinja                              use Jinja template for chat
--reasoning, -rea [on|off|auto]      Use reasoning/thinking in the chat
--reasoning-effort LEVEL             reasoning effort level given to the chat
                                     template
--reasoning-budget N                 token budget for thinking
--chat-template JINJA_TEMPLATE       set custom jinja chat template
--prefill-assistant, --no-prefill-assistant  whether to prefill the
                                     assistant's response
-sps, --slot-prompt-similarity SIMILARITY  how much the prompt of a request
                                     must match the prompt of a slot
--spec-draft-hf, -hfd, -hfrd, --hf-repo-draft <user>/<model>[:quant]  Same as
                                     --hf-repo, but for the draft model
--spec-draft-model, -md, --model-draft FNAME  draft model for speculative
                                     decoding (default: unused)
--spec-draft-n-max N                 number of tokens to draft for speculative
                                     decoding (default: 3)
--spec-draft-n-min N                 minimum number of tokens to draft for
                                     speculative decoding (default: 0)
--spec-draft-ngl, -ngld, --gpu-layers-draft N  max. number of draft model
                                     layers to store in VRAM
--spec-type none,draft-simple,draft-eagle3,draft-mtp,draft-dflash,ngram-simple,ngram-map-k,ngram-map-k4v,ngram-mod,ngram-cache  comma-separated list of
                                     types of speculative decoding to use
--spec-ngram-mod-n-min N             minimum number of ngram tokens to use for
                                     ngram-based speculative decoding
--spec-ngram-mod-n-max N             maximum number of ngram tokens to use for
                                     ngram-based speculative decoding
--spec-ngram-mod-n-match N           ngram-mod lookup length (default: 24)
--draft, --draft-n, --draft-max N    the argument has been removed. use
                                     --spec-draft-n-max instead
"""

# The options that every llama.cpp version has understood for years.
LEGACY_HELP_OUTPUT = """----- common params -----

-h,    --help, --usage                  print usage and exit
--version                            show version and build info
-m,    --model FNAME                 model path to load
-mm,   --mmproj FILE                 path to a multimodal projector file
--host HOST                          ip address to listen (default: 127.0.0.1)
--port PORT                          port to listen (default: 8080)
-c, --ctx-size N                     size of the prompt context
-ngl, --gpu-layers, --n-gpu-layers N max. number of layers to store in VRAM
-t, --threads N                      number of CPU threads to use during
                                     generation
-b, --batch-size N                   logical maximum batch size
-ub, --ubatch-size N                 physical maximum batch size
-np, --parallel N                    number of slots
-fa, --flash-attn                    enable Flash Attention (default: disabled)
--chat-template JINJA_TEMPLATE       set custom jinja chat template
--jinja                              use Jinja template for chat
--no-webui                           disable the Web UI
--reasoning, -rea [on|off|auto]      Use reasoning/thinking in the chat
--reasoning-effort LEVEL             reasoning effort level
--parallel-seqs N                    number of parallel sequences
--log-verbosity N                    set the log verbosity threshold
--no-warmup                          do not warmup the model
--no-mmap                            do not memory-map model
--mlock                              force system to keep model in RAM
--numa TYPE                          attempt optimizations that help on some
                                     NUMA systems
--lora FNAME                         apply LoRA adapter
--prompt-cache FNAME                 file to cache prompt state
--metrics                            enable prometheus metrics
--props                              enable changing global properties
--slots                              enable slots monitoring endpoint
--no-slots                           disable slots monitoring endpoint
--timeout N                          server read/write timeout in seconds
--threads-http N                     number of threads used to process HTTP
                                     requests
"""


def write_fake_server(directory: Path, help_output: str,
                      name: str = 'llama-server') -> Path:
    """Write an executable script that prints `help_output` for `--help`."""
    binary_path = directory / name
    binary_path.write_text('#!/bin/sh\n'
                           "cat <<'LLAMA_HELP_EOF'\n"
                           f'{help_output}'
                           'LLAMA_HELP_EOF\n')
    binary_path.chmod(0o755)
    return binary_path
