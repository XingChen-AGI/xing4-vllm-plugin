# SPDX-License-Identifier: Apache-2.0
"""Out-of-tree Xing4.1-Preview compatibility for vLLM.

Xing4.1-Preview checkpoints are DeepSeek-V3.2 style models (MLA attention +
DSA indexer + MoE + optional MTP) that ship a custom ``model_type``
(``"Xing4.1-Preview"``) in config.json while reusing the in-tree
``DeepseekV32ForCausalLM`` architecture. The model implementation therefore
comes from vLLM itself; this module contributes the compatibility layers,
registered through its own ``vllm.general_plugins`` entry point so it works
standalone (``VLLM_PLUGINS=xing4_1_preview``) or alongside other Xing4
entry points:

- ``model_type`` recognition (``_CONFIG_REGISTRY`` entries);
- ``xing4_1_preview`` and ``xing4_0`` names for the Xing-family reasoning
  and tool-call parsers (shared implementations in ``parsers/``);
- MLA recognition in the model-arch convertor (``ModelConfig.use_mla``);
- MTP draft remapping in ``SpeculativeConfig.hf_config_override``;
- thinking enabled by default for the Xing-family reasoning parsers, with
  server- and request-level overrides preserved;
- query-only RoPE support on ``DeepseekScalingRotaryEmbedding.forward_cuda``
  for the DSA indexer path.

The module imports only the standard library at import time. vLLM loads
general plugins in the API process, engine core, and worker processes, so
registration must stay cheap, lazy, and safe to call more than once.
"""

from __future__ import annotations

import logging
import os

from vllm_xing4_plugin.common import patches, registry
from vllm_xing4_plugin.parsers import (
    REASONING_PARSER_CLASS,
    REASONING_PARSER_MODULE,
    TOOL_PARSER_CLASS,
    TOOL_PARSER_MODULE,
)

__all__ = [
    "MODEL_TYPE",
    "PARSER_ALIAS",
    "PARSER_NAME",
    "TESTED_VLLM",
    "register",
]

logger = logging.getLogger(__name__)

MODEL_TYPE = "Xing4.1-Preview"
TESTED_VLLM = "2e09247c2d7b6b97d13af6e71a85bf8d1271deb6"

# Parser registry names. ``xing4_0`` keeps existing serving configs (e.g.
# ``--tool-call-parser xing4_0``) working when only this entry point is
# allowlisted; ``xing4_1_preview`` is the forward-looking name.
PARSER_NAME = "xing4_1_preview"
PARSER_ALIAS = "xing4_0"
_PARSER_NAMES = (PARSER_NAME, PARSER_ALIAS)

# Further Xing4-family ``model_type`` aliases (comma/space separated) can be
# added at runtime through ``XING4_PLUGIN_MODEL_TYPES`` without changing the
# plugin. Aliases resolve at each use, so new names take effect even without
# re-registering the plugin (except ``_CONFIG_REGISTRY`` entries, which are
# written once per process at registration time).
_EXTRA_MODEL_TYPES_ENV = "XING4_PLUGIN_MODEL_TYPES"

# Originals captured at registration time. Kept in module globals so the
# patched wrappers below stay picklable by reference (the draft-model
# hf_overrides callable is sent to spawned engine-core processes) and still
# work if unpickled before register() ran.
_ORIG_HF_CONFIG_OVERRIDE = None
_ORIG_IS_DEEPSEEK_MLA = None


def _known_model_types() -> "frozenset[str]":
    """Model types recognized as Xing4.1-style checkpoints."""
    extras = os.environ.get(_EXTRA_MODEL_TYPES_ENV, "")
    extra_types = {t.strip() for t in extras.replace(",", " ").split() if t.strip()}
    return frozenset({MODEL_TYPE, *extra_types})


def _register_config() -> None:
    """Expose Xing4.1-Preview through vLLM's model-type registry.

    Xing4.1-Preview checkpoints are DeepSeek-V3 style configs (MLA attention
    + MoE), so the existing ``DeepseekV3Config`` (from HuggingFace
    Transformers) is reused, mirroring the Xing4_0 registration.
    """
    registry.register_config_name(_known_model_types())


def _register_reasoning_parser() -> None:
    """Register the Xing-family reasoning parser under both names."""
    registry.register_reasoning_parser(
        _PARSER_NAMES,
        REASONING_PARSER_MODULE,
        REASONING_PARSER_CLASS,
    )


def _register_tool_parser() -> None:
    """Register the Xing-family tool-call parser under both names."""
    registry.register_tool_parser(
        _PARSER_NAMES,
        TOOL_PARSER_MODULE,
        TOOL_PARSER_CLASS,
    )


def hf_config_override_xing4_1(hf_config, *args, **kwargs):
    """Wrap ``SpeculativeConfig.hf_config_override`` for Xing4.1 MTP drafts.

    Xing4.1 MTP draft checkpoints keep ``model_type: "Xing4.1-Preview"``;
    remap them to the DeepSeek MTP path and delegate, so vLLM derives
    ``n_predict`` and the ``DeepSeekMTPModel`` architecture as for
    DeepSeek-V3. Other model types (including ``xing4_0``, owned by the
    sibling ``xing4_0`` entry point) are passed through untouched.
    """
    return patches.apply_mtp_override(
        hf_config,
        args,
        kwargs,
        _known_model_types(),
        _ORIG_HF_CONFIG_OVERRIDE,
    )


hf_config_override_xing4_1._xing4_1_patch = True


def is_deepseek_mla_xing4_1(self):
    """Wrap ``ModelArchConfigConvertorBase.is_deepseek_mla`` for Xing4.1.

    ``"Xing4.1-Preview"`` is not in vLLM's model_type allowlist, so without
    this patch ``ModelConfig.use_mla`` stays False and both the MLA
    attention and the DSA indexer path stay disabled (the convertor would
    also miscompute ``head_size``, which must be ``kv_lora_rank +
    qk_rope_head_dim`` for MLA). Other model types fall through to whatever
    was installed before (the sibling Xing4_0 patch or vLLM's original).
    """
    return patches.apply_is_deepseek_mla(
        self,
        _known_model_types(),
        _ORIG_IS_DEEPSEEK_MLA,
    )


is_deepseek_mla_xing4_1._xing4_1_patch = True


def _patch_speculative_config() -> None:
    """Teach SpeculativeConfig about Xing4.1 MTP draft configs."""
    global _ORIG_HF_CONFIG_OVERRIDE
    from vllm.config.speculative import SpeculativeConfig

    current = SpeculativeConfig.__dict__.get("hf_config_override")
    current = getattr(current, "__func__", current)  # unwrap staticmethod
    if getattr(current, "_xing4_1_patch", False):
        return  # already patched by this module; keep the first original
    _ORIG_HF_CONFIG_OVERRIDE = current
    SpeculativeConfig.hf_config_override = staticmethod(hf_config_override_xing4_1)


def _patch_model_arch_convertor() -> None:
    """Teach the model-arch convertor that Xing4.1 uses DeepSeek MLA."""
    global _ORIG_IS_DEEPSEEK_MLA
    from vllm.transformers_utils.model_arch_config_convertor import (
        ModelArchConfigConvertorBase,
    )

    current = ModelArchConfigConvertorBase.__dict__.get("is_deepseek_mla")
    if getattr(current, "_xing4_1_patch", False):
        return  # already patched by this module; keep the first original
    _ORIG_IS_DEEPSEEK_MLA = current
    ModelArchConfigConvertorBase.is_deepseek_mla = is_deepseek_mla_xing4_1


def register() -> None:
    """Register Xing4.1-Preview with vLLM's ``vllm.general_plugins``."""
    import vllm

    _register_config()
    _register_reasoning_parser()
    _register_tool_parser()
    patches.patch_default_thinking(_PARSER_NAMES)
    _patch_speculative_config()
    _patch_model_arch_convertor()
    patches.patch_query_only_rope()
    logger.info(
        "vllm-xing4-plugin[xing4_1_preview]: registered support for model_type "
        "%s (tested against vLLM commit %s, running %s, model types: %s, "
        "parsers: %s)",
        MODEL_TYPE,
        TESTED_VLLM,
        vllm.__version__,
        ", ".join(sorted(_known_model_types())),
        f"{PARSER_NAME}/{PARSER_ALIAS}",
    )
