"""Tests for OMEGA model configuration."""

import math

import pytest

from omega.model.config import OmegaConfig, omega_r0_debug_config


def test_default_config_is_valid() -> None:
    config = OmegaConfig()

    assert config.vocab_size == 16_384
    assert config.max_seq_len == 512
    assert config.d_model == 256
    assert config.n_layers == 6

    assert config.n_heads == 8
    assert config.n_kv_heads == 2
    assert config.initializer_std == 0.02

    assert config.head_dim == 32
    assert config.query_groups == 4
    assert config.kv_dim == 64
    assert math.isclose(config.attention_scale, 32**-0.5)


def test_debug_preset() -> None:
    config = omega_r0_debug_config()

    assert config.d_model == 256
    assert config.n_layers == 6
    assert config.head_dim == 32
    assert config.initializer_std == 0.02


def test_invalid_head_divisibility_rejected() -> None:
    with pytest.raises(ValueError):
        OmegaConfig(
            d_model=250,
            n_heads=8,
        )


def test_invalid_gqa_configuration_rejected() -> None:
    with pytest.raises(ValueError):
        OmegaConfig(
            n_heads=8,
            n_kv_heads=3,
        )


def test_odd_head_dimension_rejected() -> None:
    with pytest.raises(ValueError):
        OmegaConfig(
            d_model=24,
            n_heads=8,
            n_kv_heads=2,
        )


def test_invalid_dropout_rejected() -> None:
    with pytest.raises(ValueError):
        OmegaConfig(
            dropout=1.0,
        )


def test_invalid_rope_theta_rejected() -> None:
    with pytest.raises(ValueError):
        OmegaConfig(
            rope_theta=0.0,
        )


@pytest.mark.parametrize(
    "initializer_std",
    [
        0.0,
        -0.02,
        float("inf"),
        float("-inf"),
        float("nan"),
    ],
)
def test_invalid_initializer_std_rejected(
    initializer_std: float,
) -> None:
    with pytest.raises(ValueError, match="initializer_std"):
        OmegaConfig(initializer_std=initializer_std)


@pytest.mark.parametrize("initializer_std", [True, "0.02", None])
def test_non_numeric_initializer_std_rejected(
    initializer_std: object,
) -> None:
    with pytest.raises(TypeError, match="initializer_std"):
        OmegaConfig(initializer_std=initializer_std)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "field,value",
    [
        ("vocab_size", 0),
        ("max_seq_len", 0),
        ("d_model", 0),
        ("n_layers", 0),
        ("n_heads", 0),
        ("n_kv_heads", 0),
        ("ffn_hidden_size", 0),
    ],
)
def test_positive_integer_validation(
    field: str,
    value: int,
) -> None:
    kwargs = {field: value}

    with pytest.raises(ValueError):
        OmegaConfig(**kwargs)
