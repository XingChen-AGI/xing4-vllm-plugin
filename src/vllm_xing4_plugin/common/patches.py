# SPDX-License-Identifier: Apache-2.0
"""Shared vLLM compatibility patches for the Xing4 model family.

Model-version entry points call these helpers from their ``register()``
functions. Helpers that install a global patch are idempotent and chain onto
whatever is already installed, so entry points can run in any order, run more
than once, and coexist with in-tree vLLM support.

The module imports only the standard library at import time; vLLM and
Transformers are imported lazily inside the functions that need them.
"""

from __future__ import annotations

from collections.abc import Iterable

# Originals captured at registration time. Module globals keep the patched
# wrappers picklable by reference (the draft-model hf_overrides callable is
# sent to spawned engine-core processes).
_ORIG_ROPE_FORWARD_CUDA = None
_ORIG_SERVING_CHAT_INIT = None
_ORIG_ONLINE_RENDERER_INIT = None

# Parser names whose requests default to enable_thinking=True. Populated by
# patch_default_thinking() as version entry points register.
_DEFAULT_THINKING_PARSERS: set[str] = set()


# ---------------------------------------------------------------------------
# Speculative decoding (MTP) and MLA recognition
# ---------------------------------------------------------------------------


def apply_mtp_override(
    hf_config,
    args: tuple,
    kwargs: dict,
    model_types: Iterable[str],
    orig=None,
):
    """Remap Xing-family draft model types to vLLM's ``deepseek_mtp`` path.

    Wraps ``SpeculativeConfig.hf_config_override`` for checkpoints that keep
    their vendor ``model_type`` in the MTP draft config. Newer vLLM passes a
    second ``transformers_mtp_overrides`` argument, either positionally or as
    a keyword (and may bind it with ``functools.partial``). Accept and forward
    it verbatim; when it is set, vLLM's own override applies those keys and
    returns early, so the remap must be skipped.
    """
    from vllm.config.speculative import SpeculativeConfig

    mtp_overrides = kwargs.get("transformers_mtp_overrides", None)
    if mtp_overrides is None and args:
        mtp_overrides = args[0]
    if mtp_overrides is None and (
        getattr(hf_config, "model_type", None) in model_types
    ):
        hf_config.model_type = "deepseek_mtp"

    if orig is None:
        # register() has not run in this process (e.g. the override callable
        # was unpickled in a fresh subprocess); whatever is installed on the
        # class is the correct next hop.
        orig = SpeculativeConfig.__dict__["hf_config_override"]
        orig = getattr(orig, "__func__", orig)
    if args:
        return orig(hf_config, *args)
    if kwargs:
        # Forward positionally: the parameter name is stable today but the
        # wrapper should not depend on it.
        return orig(hf_config, kwargs.get("transformers_mtp_overrides"))
    return orig(hf_config)


def apply_is_deepseek_mla(
    convertor,
    model_types: Iterable[str],
    orig=None,
):
    """Treat Xing-family MLA checkpoints as DeepSeek MLA in the convertor.

    Without this, the convertor miscomputes ``head_size`` (which must be
    ``kv_lora_rank + qk_rope_head_dim`` for MLA) and ``ModelConfig.use_mla``
    stays False, disabling the MLA attention and KV-cache paths.
    """
    hf_text_config = convertor.hf_text_config
    if getattr(hf_text_config, "model_type", None) in model_types:
        # Xing4 checkpoints are DeepSeek-style MLA models without
        # compress_ratios.
        return getattr(hf_text_config, "kv_lora_rank", None) is not None

    if orig is None:
        from vllm.transformers_utils.model_arch_config_convertor import (
            ModelArchConfigConvertorBase,
        )

        orig = ModelArchConfigConvertorBase.__dict__["is_deepseek_mla"]
    return orig(convertor)


# ---------------------------------------------------------------------------
# Query-only RoPE (DSA indexer path)
# ---------------------------------------------------------------------------


def _installed_rope_forward_cuda():
    """Return the currently installed ``forward_cuda`` (next hop for chaining)."""
    from vllm.model_executor.layers.rotary_embedding.deepseek_scaling_rope import (
        DeepseekScalingRotaryEmbedding,
    )

    orig = DeepseekScalingRotaryEmbedding.__dict__["forward_cuda"]
    return getattr(orig, "__func__", orig)


def query_only_rope_forward_cuda(self, positions, query, key=None, offsets=None):
    """Wrap ``DeepseekScalingRotaryEmbedding.forward_cuda`` for query-only RoPE.

    vLLM's DSA indexer path rotates only the query tensor and calls
    ``rotary_emb(positions, q_pe)`` with ``key=None``. ``forward_cuda``
    forwards that straight into ``flashinfer_rotary_embedding`` (which
    unconditionally does ``key.view(...)``), or falls back to
    ``forward_native`` (whose first statement is ``assert key is not
    None``), so the call crashes with::

        AttributeError: 'NoneType' object has no attribute 'view'

    When ``key`` is absent, the query is rotated with exactly the reference
    math of ``DeepseekScalingRotaryEmbedding.forward_static`` (first
    ``rotary_dim`` lanes, ``rotate_neox`` / ``rotate_gptj`` per style,
    pass-through remainder when ``rotary_dim < head_size``) and the key half
    is returned as ``None``; otherwise the installed ``forward_cuda`` runs.

    This class is selected for every MLA/DSA model whose ``rope_parameters``
    lacks ``is_deepseek_v4`` (e.g. model_type ``deepseek_v32`` and Xing4.1);
    native query-only support exists only on
    ``DeepseekV4ScalingRotaryEmbedding``, which rotates the *last*
    ``rotary_dim`` lanes instead and is therefore not a drop-in upgrade for
    DeepSeek-V3.2 style backbones.
    """
    if key is not None:
        orig = _ORIG_ROPE_FORWARD_CUDA
        if orig is None:
            # register() has not run in this process; whatever is installed
            # on the class is the correct next hop.
            orig = _installed_rope_forward_cuda()
        return orig(self, positions, query, key, offsets)

    import torch

    from vllm.model_executor.layers.rotary_embedding.common import (
        rotate_gptj,
        rotate_neox,
    )

    h = query.shape[-1]
    q = query.reshape(positions.shape[0], -1, h)
    pose = torch.add(positions, offsets) if offsets is not None else positions
    cs = self.cos_sin_cache[pose]
    cos, sin = cs.chunk(2, dim=-1)
    if self.is_neox_style:
        cos = torch.cat((cos, cos), dim=-1).unsqueeze(-2).to(query.dtype)
        sin = torch.cat((sin, sin), dim=-1).unsqueeze(-2).to(query.dtype)
        rfn = rotate_neox
    else:
        cos = cos.repeat_interleave(2, dim=-1).unsqueeze(-2).to(query.dtype)
        sin = sin.repeat_interleave(2, dim=-1).unsqueeze(-2).to(query.dtype)
        rfn = rotate_gptj
    rd = self.rotary_dim
    qr = q[..., :rd] * cos + rfn(q[..., :rd]) * sin
    q = torch.cat((qr, q[..., rd:]), dim=-1) if rd < h else qr
    return q.reshape_as(query), None


query_only_rope_forward_cuda._xing4_patch = True


def patch_query_only_rope() -> None:
    """Teach DeepseekScalingRotaryEmbedding to rotate a query-only tensor."""
    global _ORIG_ROPE_FORWARD_CUDA
    from vllm.model_executor.layers.rotary_embedding.deepseek_scaling_rope import (
        DeepseekScalingRotaryEmbedding,
    )

    current = DeepseekScalingRotaryEmbedding.__dict__.get("forward_cuda")
    current = getattr(current, "__func__", current)
    if getattr(current, "_xing4_patch", False):
        return  # already patched; keep the first original
    _ORIG_ROPE_FORWARD_CUDA = current
    DeepseekScalingRotaryEmbedding.forward_cuda = query_only_rope_forward_cuda


# ---------------------------------------------------------------------------
# Default thinking for Xing-family reasoning parsers
# ---------------------------------------------------------------------------


def _apply_thinking_default(target) -> None:
    """Install the thinking default on a serving object or its renderer."""
    if target is None:
        return
    # Current vLLM keeps the defaults on the shared renderer's
    # ChatTemplateConfig; older versions keep a dict on the serving object.
    renderer = getattr(target, "renderer", None)
    config = getattr(renderer, "chat_template_config", None)
    if config is not None:
        defaults = getattr(config, "default_chat_template_kwargs", None)
        if defaults is None:
            defaults = {}
            config.default_chat_template_kwargs = defaults
        defaults.setdefault("enable_thinking", True)
        return
    defaults = getattr(target, "default_chat_template_kwargs", None)
    if defaults is None:
        defaults = {}
        target.default_chat_template_kwargs = defaults
    defaults.setdefault("enable_thinking", True)


def serving_chat_init_xing4(self, *args, **kwargs):
    """Enable thinking before vLLM renders the chat template.

    ``ReasoningParser.adjust_request`` runs after template rendering, so the
    default must be installed on the serving objects instead. Both objects
    are updated because older vLLM keeps separate default dictionaries on
    ``OpenAIServingChat`` and ``OnlineRenderer``. ``setdefault`` preserves an
    explicit server default, and request-level kwargs retain their normal
    higher priority.
    """
    _ORIG_SERVING_CHAT_INIT(self, *args, **kwargs)
    if kwargs.get("reasoning_parser") not in _DEFAULT_THINKING_PARSERS:
        return
    _apply_thinking_default(self)
    _apply_thinking_default(getattr(self, "online_renderer", None))


serving_chat_init_xing4._xing4_patch = True


def online_renderer_init_xing4(self, *args, **kwargs):
    """Enable thinking when vLLM wires parsers through OnlineRenderer.

    Recent vLLM no longer passes ``reasoning_parser`` to
    ``OpenAIServingChat.__init__``; it constructs ``OnlineRenderer`` with the
    parser name and keeps chat-template defaults on the shared renderer's
    ``ChatTemplateConfig``.
    """
    _ORIG_ONLINE_RENDERER_INIT(self, *args, **kwargs)
    if kwargs.get("reasoning_parser") not in _DEFAULT_THINKING_PARSERS:
        return
    _apply_thinking_default(self)


online_renderer_init_xing4._xing4_patch = True


def _patch_serving_chat_default_thinking() -> None:
    """Patch ``OpenAIServingChat.__init__`` for default thinking."""
    global _ORIG_SERVING_CHAT_INIT
    try:
        from vllm.entrypoints.openai.chat_completion.serving import (
            OpenAIServingChat,
        )
    except ImportError:
        # Compatibility with vLLM versions before the chat-completion package
        # was split into its own module.
        from vllm.entrypoints.openai.serving_chat import OpenAIServingChat

    current = OpenAIServingChat.__dict__.get("__init__")
    if getattr(current, "_xing4_patch", False):
        return
    _ORIG_SERVING_CHAT_INIT = current
    OpenAIServingChat.__init__ = serving_chat_init_xing4


def _patch_online_renderer_default_thinking() -> None:
    """Patch ``OnlineRenderer.__init__`` for default thinking when present."""
    global _ORIG_ONLINE_RENDERER_INIT
    try:
        from vllm.renderers.online_renderer import OnlineRenderer
    except ImportError:
        # Older vLLM layouts may expose the class elsewhere.
        try:
            from vllm.entrypoints.openai.online_renderer import OnlineRenderer
        except ImportError:
            return

    current = OnlineRenderer.__dict__.get("__init__")
    if getattr(current, "_xing4_patch", False):
        return
    _ORIG_ONLINE_RENDERER_INIT = current
    OnlineRenderer.__init__ = online_renderer_init_xing4


def patch_default_thinking(parser_names: Iterable[str]) -> None:
    """Default ``enable_thinking`` to true for the given reasoning parsers."""
    _DEFAULT_THINKING_PARSERS.update(parser_names)
    _patch_serving_chat_default_thinking()
    _patch_online_renderer_default_thinking()
