from enum import Enum


# `StrEnum` is a Python 3.11 feature that can be used here.
class AllTagsSortBy(str, Enum):
    FREQUENCY = 'Frequency'
    NAME = 'Name'
    LENGTH = 'Length'


class SortOrder(str, Enum):
    ASCENDING = 'Ascending'
    DESCENDING = 'Descending'


class CaptionPosition(str, Enum):
    BEFORE_FIRST_TAG = 'Insert before first tag'
    AFTER_LAST_TAG = 'Insert after last tag'
    OVERWRITE_FIRST_TAG = 'Overwrite first tag'
    OVERWRITE_ALL_TAGS = 'Overwrite all tags'
    DO_NOT_ADD = 'Do not add to tags'


class ThinkingMode(str, Enum):
    """
    Whether the captioning model should use thinking (chain-of-thought
    reasoning) when the model and its chat template support it. The value is
    passed to `llama-server` via its `--reasoning` argument.
    """
    AUTO = 'Model default (auto)'
    ENABLED = 'Enabled'
    DISABLED = 'Disabled'


class ReasoningEffort(str, Enum):
    """
    The reasoning effort level passed to the chat template via the
    `--reasoning-effort` argument of `llama-server`. Only applies to models
    whose templates support it.
    """
    DEFAULT = 'Model default'
    MINIMAL = 'Minimal'
    LOW = 'Low'
    MEDIUM = 'Medium'
    HIGH = 'High'
    XHIGH = 'xHigh'
    MAX = 'Max'


class SpeculativeDecoding(str, Enum):
    """
    Which kind of speculative decoding `llama-server` should use. All of them
    produce the same output as normal decoding, but can generate tokens faster
    while the GPU is not saturated.
    """
    AUTO = 'Auto (use what the model offers)'
    DISABLED = 'Disabled'
    NGRAM = 'N-gram self-speculation (no draft model)'
    MTP = 'MTP heads built into the model'
    DRAFT_MODEL = 'Draft model (separate GGUF)'


class FlashAttentionMode(str, Enum):
    """The value for the `--flash-attn` argument of `llama-server`."""
    AUTO = 'Auto (server default)'
    ON = 'Force on'
    OFF = 'Force off'


class KvCacheType(str, Enum):
    """The data type of the KV cache (`--cache-type-k`/`--cache-type-v`)."""
    AUTO = 'Auto (F16)'
    F16 = 'F16'
    Q8_0 = 'Q8_0'
    Q4_0 = 'Q4_0'


class MoEOffloadMode(str, Enum):
    """
    How the expert weights of a Mixture-of-Experts model are placed.
    `Auto` leaves the placement to llama.cpp's automatic memory fitting.
    """
    AUTO = 'Auto (let llama.cpp fit the model)'
    CPU_ALL = 'Keep all expert weights in RAM'
    CPU_FIRST_N = 'Keep experts of the first N layers in RAM'
