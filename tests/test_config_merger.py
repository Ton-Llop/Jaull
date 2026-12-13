from __future__ import annotations

from jaull.domain.enrichment import GgufHeaderMetadata
from jaull.domain.estimation import ConfigurationSource
from jaull.domain.model import ModelConfig
from jaull.metadata import config_merger


def test_only_gguf_produces_gguf_sourced_config() -> None:
    header = GgufHeaderMetadata(
        architecture="llama",
        context_length=8192,
        embedding_length=4096,
        block_count=32,
        head_count=32,
        head_count_kv=8,
        rope_dim=128,
    )
    enriched = config_merger.merge(gguf_header=header, base_config=None)
    assert enriched is not None
    assert enriched.config.num_hidden_layers == 32
    assert enriched.config.num_key_value_heads == 8
    assert enriched.sources["num_hidden_layers"] is ConfigurationSource.GGUF_HEADER


def test_only_base_config_used_when_no_header() -> None:
    base = ModelConfig(
        num_hidden_layers=28,
        num_attention_heads=28,
        num_key_value_heads=4,
        hidden_size=3584,
        max_position_embeddings=32768,
    )
    enriched = config_merger.merge(gguf_header=None, base_config=base)
    assert enriched is not None
    assert enriched.config.num_hidden_layers == 28
    assert (
        enriched.sources["num_hidden_layers"]
        is ConfigurationSource.BASE_MODEL_CONFIG
    )


def test_quantization_config_is_preserved_from_base_config() -> None:
    base = ModelConfig(
        num_hidden_layers=28,
        quantization_config={
            "bits": 4,
            "quant_method": "awq",
            "group_size": 128,
        },
    )

    enriched = config_merger.merge(gguf_header=None, base_config=base)

    assert enriched is not None
    assert enriched.config.quantization_config == {
        "bits": 4,
        "quant_method": "awq",
        "group_size": 128,
    }
    assert (
        enriched.sources["quantization_config"]
        is ConfigurationSource.BASE_MODEL_CONFIG
    )


def test_matching_values_are_not_recorded_as_conflicts() -> None:
    header = GgufHeaderMetadata(
        architecture="llama",
        block_count=32,
        head_count=32,
    )
    base = ModelConfig(num_hidden_layers=32, num_attention_heads=32)
    enriched = config_merger.merge(gguf_header=header, base_config=base)
    assert enriched is not None
    assert enriched.conflicts == []
    assert enriched.config.num_hidden_layers == 32


def test_conflicting_values_favour_gguf_and_record_conflict() -> None:
    header = GgufHeaderMetadata(architecture="llama", context_length=8192)
    base = ModelConfig(max_position_embeddings=131072)
    enriched = config_merger.merge(gguf_header=header, base_config=base)
    assert enriched is not None
    assert enriched.config.max_position_embeddings == 8192  # GGUF wins
    assert enriched.conflicts
    assert (
        enriched.sources["max_position_embeddings"]
        is ConfigurationSource.GGUF_HEADER
    )


def test_merge_carries_the_sliding_window_flag_with_the_window() -> None:
    """A GGUF repo estimates from the base config, so the flag has to survive.

    The window number alone is not enough: Qwen2.5 declares one and switches it
    off, and losing the flag on the way through the merger is indistinguishable
    from a config that never had it.
    """
    base = ModelConfig(
        num_hidden_layers=28,
        num_attention_heads=12,
        num_key_value_heads=2,
        hidden_size=1536,
        max_position_embeddings=32768,
        sliding_window=32768,
        use_sliding_window=False,
    )
    header = GgufHeaderMetadata(
        architecture="qwen2",
        context_length=32768,
        embedding_length=1536,
        block_count=28,
        head_count=12,
        head_count_kv=2,
        rope_dim=128,
    )

    enriched = config_merger.merge(gguf_header=header, base_config=base)

    assert enriched is not None
    assert enriched.config.sliding_window == 32768
    assert enriched.config.use_sliding_window is False
    assert (
        enriched.sources["use_sliding_window"]
        is ConfigurationSource.BASE_MODEL_CONFIG
    )


def test_merge_leaves_the_flag_unset_when_the_base_config_omits_it() -> None:
    base = ModelConfig(
        num_hidden_layers=32,
        num_attention_heads=32,
        hidden_size=4096,
        sliding_window=4096,
    )

    enriched = config_merger.merge(gguf_header=None, base_config=base)

    assert enriched is not None
    assert enriched.config.sliding_window == 4096
    assert enriched.config.use_sliding_window is None
    assert "use_sliding_window" not in enriched.sources


def test_a_multimodal_base_config_does_not_mark_a_text_only_gguf_as_composite() -> None:
    """Regression found on a B60 box: Qwen3.8-27B's base config nests a text and a vision
    config, which marked its GGUF as a multimodal composite and left the KV cache unknown. The
    GGUF holds only the text decoder and its header states the attention dimensions itself."""
    base = ModelConfig(
        raw_flags={"text_config": {"num_hidden_layers": 64}, "vision_config": {}, "tie": True},
    )
    header = GgufHeaderMetadata(
        architecture="qwen35", embedding_length=5120, block_count=64,
        head_count=24, head_count_kv=4,
    )

    enriched = config_merger.merge(gguf_header=header, base_config=base)

    assert enriched is not None
    assert enriched.config.num_hidden_layers == 64
    assert "text_config" not in enriched.config.raw_flags
    assert "vision_config" not in enriched.config.raw_flags
    assert enriched.config.raw_flags["tie"] is True  # everything else is kept

    without_header = config_merger.merge(gguf_header=None, base_config=base)
    assert without_header is not None
    assert "text_config" in without_header.config.raw_flags


def test_a_gguf_header_expert_count_marks_a_mixture_of_experts() -> None:
    """Codex's review: a qwen3moe header with no base config was read as a dense model."""
    from jaull.estimator.kv_cache import is_mixture_of_experts

    def merged(experts: int | None) -> ModelConfig:
        raw = {"qwen3moe.expert_count": experts} if experts is not None else {}
        header = GgufHeaderMetadata(
            architecture="qwen3moe", context_length=8192, embedding_length=2048,
            block_count=48, head_count=32, head_count_kv=4, rope_dim=128, raw_kv=raw,
        )
        enriched = config_merger.merge(gguf_header=header, base_config=None)
        assert enriched is not None
        return enriched.config

    assert is_mixture_of_experts(merged(128))
    assert merged(128).raw_flags["num_experts"] == 128
    assert not is_mixture_of_experts(merged(None))
