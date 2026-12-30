# SPDX-License-Identifier: Apache-2.0
"""Out-of-tree XingChen Xing4_0 support for vLLM.

The entry point imports only the standard library. vLLM loads general plugins
in the API process, engine core, and worker processes, so registration must
stay cheap, lazy, and safe to call more than once.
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
    "ARCHITECTURE",
    "MODEL_TARGET",
    "OVERRIDE_ENV",
    "PARSER_NAME",
    "TESTED_VLLM",
    "register",
]

logger = logging.getLogger(__name__)

ARCHITECTURE = "Xing4_0ForCausalLM"
PARSER_NAME = "xing4_0"
MODEL_TARGET = f"{__name__}.model:{ARCHITECTURE}"
TESTED_VLLM = "2e09247c2d7b6b97d13af6e71a85bf8d1271deb6"
OVERRIDE_ENV = "XING4_0_PLUGIN_OVERRIDE"

_TRUE = frozenset({"1", "true", "yes", "on"})
_MODEL_TYPES = frozenset({PARSER_NAME})

# Originals captured by _patch_speculative_config / _patch_model_arch_convertor.
# Kept in module globals so the patched wrappers below stay picklable by
# reference (the draft-model hf_overrides callable is sent to spawned
# engine-core processes) and still work if unpickled before register() ran.
_ORIG_HF_CONFIG_OVERRIDE = None
_ORIG_IS_DEEPSEEK_MLA = None


def _override_requested() -> bool:
    """Return whether the operator explicitly requested an override."""
    return os.environ.get(OVERRIDE_ENV, "").strip().lower() in _TRUE


def _register_config() -> None:
    """Expose Xing4_0 through vLLM's model-type registry.

    Xing4_0 checkpoints are DeepSeek-V3 style configs (MLA attention + MoE),
    so the existing ``DeepseekV3Config`` (from HuggingFace Transformers) is
    reused.
    """
    registry.register_config_name(_MODEL_TYPES)


def _register_reasoning_parser() -> None:
    """Register the Xing-family reasoning parser without importing it early."""
    registry.register_reasoning_parser(
        (PARSER_NAME,),
        REASONING_PARSER_MODULE,
        REASONING_PARSER_CLASS,
    )


def _register_tool_parser() -> None:
    """Register the Xing-family tool-call parser without importing it early."""
    registry.register_tool_parser(
        (PARSER_NAME,),
        TOOL_PARSER_MODULE,
        TOOL_PARSER_CLASS,
    )


def hf_config_override_xing4_0(hf_config, *args, **kwargs):
    """Wrap ``SpeculativeConfig.hf_config_override`` for Xing4_0 MTP drafts.

    Xing4_0 MTP draft checkpoints keep ``model_type: "xing4_0"``; remap them
    to the DeepSeek MTP path and delegate, so vLLM derives ``n_predict`` and
    the ``DeepSeekMTPModel`` architecture as for DeepSeek-V3.
    """
    return patches.apply_mtp_override(
        hf_config,
        args,
        kwargs,
        _MODEL_TYPES,
        _ORIG_HF_CONFIG_OVERRIDE,
    )


hf_config_override_xing4_0._xing4_0_patch = True


def is_deepseek_mla_xing4_0(self):
    """Wrap ``ModelArchConfigConvertorBase.is_deepseek_mla`` for Xing4_0."""
    return patches.apply_is_deepseek_mla(
        self,
        _MODEL_TYPES,
        _ORIG_IS_DEEPSEEK_MLA,
    )


is_deepseek_mla_xing4_0._xing4_0_patch = True


def _patch_speculative_config() -> None:
    """Teach SpeculativeConfig about Xing4_0 MTP draft configs."""
    global _ORIG_HF_CONFIG_OVERRIDE
    from vllm.config.speculative import SpeculativeConfig

    current = SpeculativeConfig.__dict__.get("hf_config_override")
    current = getattr(current, "__func__", current)  # unwrap staticmethod
    if getattr(current, "_xing4_0_patch", False):
        return  # already patched by this module; keep the first original
    _ORIG_HF_CONFIG_OVERRIDE = current
    SpeculativeConfig.hf_config_override = staticmethod(hf_config_override_xing4_0)


def _patch_model_arch_convertor() -> None:
    """Teach the model-arch convertor that Xing4_0 uses DeepSeek-style MLA."""
    global _ORIG_IS_DEEPSEEK_MLA
    from vllm.transformers_utils.model_arch_config_convertor import (
        ModelArchConfigConvertorBase,
    )

    current = ModelArchConfigConvertorBase.__dict__.get("is_deepseek_mla")
    if getattr(current, "_xing4_0_patch", False):
        return  # already patched by this module; keep the first original
    _ORIG_IS_DEEPSEEK_MLA = current
    ModelArchConfigConvertorBase.is_deepseek_mla = is_deepseek_mla_xing4_0


def register() -> None:
    """Register Xing4_0 with vLLM's ``vllm.general_plugins`` entry point."""
    import vllm
    from vllm import ModelRegistry

    if (
        ARCHITECTURE in ModelRegistry.get_supported_archs()
        and not _override_requested()
    ):
        logger.info(
            "vllm-xing4-plugin[xing4_0]: %s is already supported in tree; "
            "standing down. Set %s=1 to override.",
            ARCHITECTURE,
            OVERRIDE_ENV,
        )
        return

    _register_config()
    _register_reasoning_parser()
    _register_tool_parser()
    _patch_speculative_config()
    _patch_model_arch_convertor()
    ModelRegistry.register_model(ARCHITECTURE, MODEL_TARGET)
    logger.info(
        "vllm-xing4-plugin[xing4_0]: registered %s -> %s "
        "(tested against vLLM commit %s, running %s)",
        ARCHITECTURE,
        MODEL_TARGET,
        TESTED_VLLM,
        vllm.__version__,
    )
