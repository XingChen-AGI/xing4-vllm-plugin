# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""No-GPU smoke tests for the Xing4.1-Flash compatibility module.

Run:  python -m pytest tests/xing4_1/test_flash.py -q

The tests cover the compatibility layers contributed by
``vllm_xing4_plugin.xing4_1.flash`` (model-type recognition, config
normalization to DeepSeek-V3.2, shared-indexer configuration, reasoning /
tool-call parser registration, MTP draft remapping and query-only RoPE).
The model implementation itself comes from vLLM's in-tree
``DeepseekV32ForCausalLM``; the parsers reuse the shared Xing4 family
implementations in ``vllm_xing4_plugin.parsers``.
"""

from types import SimpleNamespace

import pytest

import vllm_xing4_plugin.common.patches as common_patches
import vllm_xing4_plugin.xing4_1.flash as xing4_1_flash
from vllm_xing4_plugin.xing4_1.flash import (
    MODEL_TYPE,
    PARSER_ALIAS,
    PARSER_NAME,
)
from vllm_xing4_plugin.xing4_1.flash_config import (
    CANONICAL_ARCHITECTURE,
    CANONICAL_MODEL_TYPE,
    VENDOR_ARCHITECTURE,
    Xing4_1FlashConfig,
)


@pytest.fixture(autouse=True)
def _register_plugin():
    # Idempotent: a second registration must not double-wrap.
    xing4_1_flash.register()
    xing4_1_flash.register()


def test_entry_point_discoverable():
    from importlib.metadata import entry_points

    eps = entry_points(group="vllm.general_plugins")
    matches = [e for e in eps if e.name == "xing4_1_flash"]
    assert matches, "no 'xing4_1_flash' entry point in vllm.general_plugins"
    assert matches[0].value == "vllm_xing4_plugin.xing4_1.flash:register"


def test_config_registry_includes_xing41_flash():
    from vllm.transformers_utils.config import _CONFIG_REGISTRY

    assert MODEL_TYPE in _CONFIG_REGISTRY
    assert _CONFIG_REGISTRY[MODEL_TYPE] is Xing4_1FlashConfig


def test_config_normalizes_to_deepseek_v32():
    config = Xing4_1FlashConfig(
        model_type=MODEL_TYPE,
        architectures=[VENDOR_ARCHITECTURE],
        num_hidden_layers=5,
        index_topk=2048,
        indexer_types=["full", "full", "shared", "shared", "shared"],
        index_topk_freq=4,
        index_skip_topk_offset=2,
        use_index_cache=True,
    )

    assert config.model_type == CANONICAL_MODEL_TYPE
    assert config.architectures == [CANONICAL_ARCHITECTURE]
    # Shared-indexer fields survive the normalization.
    assert config.indexer_types == [
        "full",
        "full",
        "shared",
        "shared",
        "shared",
    ]
    assert config.index_topk_freq == 4
    assert config.index_skip_topk_offset == 2
    assert config.use_index_cache is True


def test_shared_indexer_layers_are_detected():
    from vllm.model_executor.models.utils import compute_skip_topk_layers

    config = Xing4_1FlashConfig(
        model_type=MODEL_TYPE,
        architectures=[VENDOR_ARCHITECTURE],
        num_hidden_layers=5,
        index_topk=2048,
        indexer_types=["full", "full", "shared", "shared", "shared"],
        index_topk_freq=4,
        index_skip_topk_offset=2,
    )

    assert compute_skip_topk_layers(config) == {2, 3, 4}


def test_parsers_registered_under_both_names():
    """Both parser names must exist with only this entry point allowlisted."""
    from vllm.reasoning.abs_reasoning_parsers import ReasoningParserManager
    from vllm.tool_parsers.abstract_tool_parser import ToolParserManager

    for name in (PARSER_NAME, PARSER_ALIAS):
        assert ReasoningParserManager.lazy_parsers[name] == (
            "vllm_xing4_plugin.parsers.reasoning",
            "Xing4ReasoningParser",
        ), name
        assert ToolParserManager.lazy_parsers[name] == (
            "vllm_xing4_plugin.parsers.tool_call",
            "Xing4ToolParser",
        ), name


def _init_fake_serving_chat(monkeypatch, reasoning_parser, defaults=None):
    serving = SimpleNamespace()

    def original_init(self, *args, **kwargs):
        self.default_chat_template_kwargs = dict(defaults or {})
        self.online_renderer = SimpleNamespace(
            default_chat_template_kwargs=dict(defaults or {})
        )

    monkeypatch.setattr(
        common_patches, "_ORIG_SERVING_CHAT_INIT", original_init
    )
    common_patches.serving_chat_init_xing4(
        serving,
        reasoning_parser=reasoning_parser,
    )
    return serving


@pytest.mark.parametrize("parser_name", [PARSER_NAME, PARSER_ALIAS])
def test_serving_chat_enables_thinking_by_default(monkeypatch, parser_name):
    serving = _init_fake_serving_chat(monkeypatch, parser_name)

    assert serving.default_chat_template_kwargs["enable_thinking"] is True
    assert serving.online_renderer.default_chat_template_kwargs[
        "enable_thinking"
    ] is True


def test_serving_chat_preserves_explicit_server_default(monkeypatch):
    serving = _init_fake_serving_chat(
        monkeypatch,
        PARSER_NAME,
        defaults={"enable_thinking": False},
    )

    assert serving.default_chat_template_kwargs["enable_thinking"] is False
    assert serving.online_renderer.default_chat_template_kwargs[
        "enable_thinking"
    ] is False


def test_serving_chat_leaves_other_reasoning_parsers_unchanged(monkeypatch):
    serving = _init_fake_serving_chat(monkeypatch, "deepseek_r1")

    assert serving.default_chat_template_kwargs == {}
    assert serving.online_renderer.default_chat_template_kwargs == {}


def _init_fake_online_renderer(monkeypatch, reasoning_parser, defaults=None):
    config = SimpleNamespace(default_chat_template_kwargs=defaults)
    renderer = SimpleNamespace(chat_template_config=config)
    online_renderer = SimpleNamespace(renderer=renderer)

    def original_init(self, *args, **kwargs):
        return None

    monkeypatch.setattr(
        common_patches, "_ORIG_ONLINE_RENDERER_INIT", original_init
    )
    common_patches.online_renderer_init_xing4(
        online_renderer,
        reasoning_parser=reasoning_parser,
    )
    return config


@pytest.mark.parametrize("parser_name", [PARSER_NAME, PARSER_ALIAS])
def test_online_renderer_enables_thinking_by_default(monkeypatch, parser_name):
    config = _init_fake_online_renderer(monkeypatch, parser_name)

    assert config.default_chat_template_kwargs == {"enable_thinking": True}


def test_online_renderer_preserves_explicit_server_default(monkeypatch):
    config = _init_fake_online_renderer(
        monkeypatch,
        PARSER_NAME,
        defaults={"enable_thinking": False},
    )

    assert config.default_chat_template_kwargs == {"enable_thinking": False}


def test_online_renderer_leaves_other_reasoning_parsers_unchanged(monkeypatch):
    config = _init_fake_online_renderer(monkeypatch, "deepseek_r1")

    assert config.default_chat_template_kwargs is None


def test_speculative_override_maps_normalized_flash_mtp():
    """A normalized flash config takes vLLM's native V3.2 MTP path."""
    from vllm.config.speculative import SpeculativeConfig

    config = Xing4_1FlashConfig(
        model_type=MODEL_TYPE,
        architectures=[VENDOR_ARCHITECTURE],
        num_hidden_layers=5,
        index_topk=2048,
        num_nextn_predict_layers=1,
    )
    out = SpeculativeConfig.hf_config_override(config)

    assert out.model_type == "deepseek_mtp"
    assert out.architectures == ["DeepseekV32MTPModel"]
    assert out.n_predict == 1


def _rope_embedding(head_size, rotary_dim, max_positions, neox_style=True):
    import torch

    return SimpleNamespace(
        head_size=head_size,
        use_flashinfer=False,
        cos_sin_cache=torch.randn(max_positions, rotary_dim),
        is_neox_style=neox_style,
        rotary_dim=rotary_dim,
    )


def test_query_only_rope_patch_registered():
    from vllm.model_executor.layers.rotary_embedding.deepseek_scaling_rope import (
        DeepseekScalingRotaryEmbedding,
    )

    current = DeepseekScalingRotaryEmbedding.__dict__["forward_cuda"]
    assert getattr(current, "_xing4_patch", False)


def test_query_only_rope_rotates_without_key():
    import torch

    from vllm.model_executor.layers.rotary_embedding.deepseek_scaling_rope import (
        DeepseekScalingRotaryEmbedding,
    )

    head_size, rotary_dim, max_pos = 8, 6, 16
    nt, nhead = 4, 2
    positions = torch.arange(nt)
    query = torch.randn(nt, nhead, head_size)
    fake = _rope_embedding(head_size, rotary_dim, max_pos, neox_style=True)

    q_rot, key = DeepseekScalingRotaryEmbedding.forward_cuda(
        fake, positions, query
    )

    assert key is None
    assert q_rot.shape == query.shape

    cs = fake.cos_sin_cache[positions]
    cos, sin = cs.chunk(2, dim=-1)
    cos = torch.cat((cos, cos), dim=-1).unsqueeze(-2)
    sin = torch.cat((sin, sin), dim=-1).unsqueeze(-2)
    d2 = rotary_dim // 2
    x1 = query[..., :d2]
    x2 = query[..., d2:rotary_dim]
    ref_rot = torch.cat(
        (
            x1 * cos[..., :d2] - x2 * sin[..., :d2],
            x2 * cos[..., d2:] + x1 * sin[..., d2:],
        ),
        dim=-1,
    )
    expected = torch.cat((ref_rot, query[..., rotary_dim:]), dim=-1)
    assert torch.allclose(q_rot, expected)
