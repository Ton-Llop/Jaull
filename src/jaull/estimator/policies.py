"""Centralised, documented constants for the memory estimator.

Every "magic number" the estimator uses lives here. Modules import these instead
of hard-coding values so the assumptions are auditable and easy to tune.
"""

from __future__ import annotations

from jaull.domain.inference import WeightPrecision
from jaull.domain.requirements import RecommendationPriority

MiB = 1024 * 1024
GiB = 1024 * 1024 * 1024

# --------------------------------------------------------------------------
# Weight dtype -> bytes per parameter.
#
# These are the theoretical footprints. Real quantized formats add scales,
# zero-points, block metadata, etc. that this table does NOT model — those
# extras are typically well under 10 % of the weight bytes for GGUF/AWQ/GPTQ,
# but the estimator flags the result as DERIVED (not EXACT) when it uses this
# table instead of an actual file size.
# --------------------------------------------------------------------------
BYTES_PER_PARAM: dict[WeightPrecision, float] = {
    WeightPrecision.FLOAT32: 4.0,
    WeightPrecision.FLOAT16: 2.0,
    WeightPrecision.BFLOAT16: 2.0,
    WeightPrecision.INT8: 1.0,
    WeightPrecision.INT4: 0.5,
}


def bytes_per_parameter(precision: WeightPrecision) -> float:
    return BYTES_PER_PARAM[precision]


# --------------------------------------------------------------------------
# KV cache dtype default. Modern runtimes overwhelmingly keep KV in fp16 even
# when weights are int4/int8. The user can override with --kv-dtype.
# --------------------------------------------------------------------------
KV_DTYPE_DEFAULT = WeightPrecision.FLOAT16

# The recurrent state of a hybrid model's linear-attention layers is kept in float32 whatever the
# KV cache precision is. With this size, the 27B's context buffer (D120) is reproduced within 2 %.
RECURRENT_STATE_BYTES_PER_ELEMENT = 4

# --------------------------------------------------------------------------
# Runtime overhead heuristic. Meant to cover: allocator arenas, kernel
# workspaces, activation buffers, tokenizer/state tensors, small caches.
# Overhead = max(min, base + fraction * weights).
# --------------------------------------------------------------------------
OVERHEAD_BASE_BYTES = 512 * MiB
OVERHEAD_WEIGHT_FRACTION = 0.10
OVERHEAD_MIN_BYTES = 256 * MiB
# GGUF artifacts run on llama.cpp. Measured on a B60 (Vulkan, context 4096): the compute
# buffer is 90-220 MiB for 9B-32B models, so it does not grow with the weights (D120, D123).
# The 10 % fraction stays for the runtimes that have not been measured.
GGUF_OVERHEAD_WEIGHT_FRACTION = 0.0
# ... and its base is 256 MiB, 1.17x the largest compute buffer measured (218 MiB, 32B), D123.
GGUF_OVERHEAD_BASE_BYTES = 256 * MiB
# A GGUF on the CPU, loaded without mmap: llama.cpp's compute buffer was 55-200 MiB in 77 runs
# of 0.5B-14B models (docs/TFG/resultados-cpu.md, resultados-cpu-2.md).
CPU_COMPUTE_ALLOWANCE_BYTES = 256 * MiB

# --------------------------------------------------------------------------
# Device reserve: memory we tell the user to LEAVE unused on the device
# (display server, other processes, driver working set). Applied only for
# GPU/AUTO with a GPU present. The CLI exposes this as --device-reserve-gib.
# --------------------------------------------------------------------------
DEVICE_RESERVE_DEFAULT_BYTES = 512 * MiB
RAM_RESERVE_DEFAULT_BYTES = 512 * MiB
# llama.cpp's own fit leaves 1024 MiB free, and that was Jaull's GGUF headroom until D134. It is
# now the larger of 512 MiB and 3 % of the card: the 6 GiB RTX 2060 needed between 256 and 512 MiB
# with the context full, and the 24 GiB B60 more than 668 MiB to reject its one case that did not
# fit (docs/TFG/resultats-marges-2060.md). It replaces the percentage margin below (D123), and
# 1024 MiB stays when the card's capacity is unknown. CPU execution uses the RAM headroom instead.
GGUF_DEVICE_HEADROOM_BYTES = 1024 * MiB
GGUF_DEVICE_HEADROOM_MIN_BYTES = 512 * MiB
GGUF_DEVICE_HEADROOM_FRACTION = 0.03


def gguf_device_headroom_bytes(vram_total_bytes: int | None) -> int:
    """VRAM a GGUF plan leaves free on a card of this capacity (D134)."""
    if not vram_total_bytes:
        return GGUF_DEVICE_HEADROOM_BYTES
    share = int(GGUF_DEVICE_HEADROOM_FRACTION * vram_total_bytes)
    return max(GGUF_DEVICE_HEADROOM_MIN_BYTES, share)


# 1 GiB is left free in RAM when a GGUF runs on the CPU. It also covers the KV that
# Jaull still underestimates (sliding-window models), now that the overhead is the measured one.
GGUF_RAM_HEADROOM_BYTES = 1024 * MiB

# --------------------------------------------------------------------------
# Safety margin percentage applied on top of the sum of everything else.
# Exposed via --safety-margin-percent (0 to disable). GGUF does not use the default
# percentage (see GGUF_DEVICE_HEADROOM_BYTES); an explicit value still applies.
# --------------------------------------------------------------------------
SAFETY_MARGIN_DEFAULT_PERCENT = 10.0

# --------------------------------------------------------------------------
# Compatibility ratio thresholds (fraction of available memory).
# --------------------------------------------------------------------------
COMFORTABLE_MAX = 0.75
COMPATIBLE_MAX = 0.90
TIGHT_MAX = 1.00

# --------------------------------------------------------------------------
# Default GGUF quantization when the user does not specify one. Q4_K_M is
# the quality/size sweet spot most repositories publish; if it is not
# present, gguf_selection falls back to the median-sized variant.
# --------------------------------------------------------------------------
DEFAULT_GGUF_QUANTIZATION = "Q4_K_M"

# --------------------------------------------------------------------------
# Context sweep: the contexts at which a model's memory is estimated. These are the sizes people
# actually pick for ``-c``/``--ctx-size``, not a measurement. The largest one that fits is only
# as good as this list: when the whole list fits, the real limit may be higher.
# --------------------------------------------------------------------------
CONTEXT_LADDER: tuple[int, ...] = (2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144)


# --------------------------------------------------------------------------
# Automatic configuration selection ladders — priority → ordered rungs.
# Consumed by ``estimator.configuration.select_configuration``. Ladders are
# tried in order against the quantizations a repository actually publishes;
# nothing here assumes a given name exists.
# --------------------------------------------------------------------------
QUANTIZATION_LADDERS: dict[RecommendationPriority, tuple[str, ...]] = {
    RecommendationPriority.QUALITY: ("Q6_K", "Q5_K_M", "Q4_K_M", "Q4_K_S", "Q3_K_M"),
    RecommendationPriority.BALANCED: ("Q5_K_M", "Q4_K_M", "Q4_K_S", "Q3_K_M"),
    RecommendationPriority.SPEED: ("Q4_K_M", "Q4_K_S", "Q3_K_M", "Q3_K_S"),
    RecommendationPriority.MEMORY: ("Q4_K_S", "Q3_K_M", "Q3_K_S", "Q2_K"),
}

# Below this the quality loss is severe enough that it is only worth offering
# when nothing else fits at all. The line is Q3_K_S in bits per weight (about 3.4): every
# llama.cpp quantization that stores no more than that is listed, the `IQ1`/`IQ2` family
# included. Speed and Memory ladders still use the small ones on purpose.
AGGRESSIVE_QUANTIZATIONS: frozenset[str] = frozenset(
    {
        "Q1_0",
        "IQ1_S", "IQ1_M",
        "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ2_M",
        "Q2_K", "Q2_K_S", "Q2_K_L", "Q2_K_XL",
        "IQ3_XXS", "IQ3_XS",
        "Q3_K_S",
    }
)

# The 3-bit quantizations above that line. Quality and Balanced use them as a tie-break before
# model size: among equally capable and runnable plans, one at 4 bits or more goes first.
LOW_BIT_QUANTIZATIONS: frozenset[str] = frozenset(
    {"Q3_K_M", "Q3_K_L", "Q3_K_XL", "IQ3_S", "IQ3_M"}
)

# dtype ladder for Transformers repositories. int8/int4 are theoretical: no
# quantized artifact is confirmed to exist, so picking them lowers confidence.
TRANSFORMERS_DTYPE_LADDER: tuple[WeightPrecision, ...] = (
    WeightPrecision.FLOAT16,
    WeightPrecision.INT8,
    WeightPrecision.INT4,
)

THEORETICAL_DTYPES: frozenset[WeightPrecision] = frozenset(
    {WeightPrecision.INT8, WeightPrecision.INT4}
)

# Bound alternate-plan metadata work while always retaining the selected rung.
MAX_GGUF_PLAN_VARIANTS = 8
