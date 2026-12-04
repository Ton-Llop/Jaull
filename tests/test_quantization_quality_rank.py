"""Quality ranks quantizations by name, not only the ten classic llama.cpp ones."""

from __future__ import annotations

from types import SimpleNamespace

from jaull.domain.execution_plans import ArtifactVariantFormat
from jaull.recommendation.engine_v2 import _CLASSIC_QUANTIZATIONS, _quantization_quality_rank


def _rank(quant: str) -> float:
    plan = SimpleNamespace(artifact=SimpleNamespace(format=ArtifactVariantFormat.GGUF,
                                                    quantization=quant))
    return _quantization_quality_rank(plan)  # type: ignore[arg-type]


def test_classic_names_keep_their_old_ranks() -> None:
    assert [_rank(name) for name in _CLASSIC_QUANTIZATIONS] == list(range(10))


def test_unsloth_xl_mixes_are_ordered_by_bits_then_mix() -> None:
    # The 96 GiB case: Q3_K_XL used to tie with Q4_K_XL as "unknown" and won on memory headroom.
    assert _rank("Q4_K_XL") < _rank("Q3_K_XL")
    assert _rank("Q8_0") < _rank("Q6_K_XL") < _rank("Q6_K") < _rank("Q5_K_XL") < _rank("Q5_K_M")
    assert _rank("Q4_K_XL") < _rank("Q4_K_M") < _rank("Q4_K_S") < _rank("IQ4_XS") < _rank("Q3_K_M")
    assert _rank("UD-Q4_K_M") == _rank("Q4_K_M")
    assert _rank("BF16") == _rank("F16")


def test_low_bit_names_rank_below_the_classics_and_unknown_names_last() -> None:
    # Below Q2_K they share one slot; the aggressive-quantization axis already sorts them last.
    assert _rank("Q2_K") < _rank("IQ2_XXS") == _rank("IQ1_M") < _rank("MXFP4")
    assert _rank("MXFP4") == len(_CLASSIC_QUANTIZATIONS)
