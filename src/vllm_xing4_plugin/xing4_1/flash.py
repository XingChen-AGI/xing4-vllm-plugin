# SPDX-License-Identifier: Apache-2.0
"""Out-of-tree Xing4.1-Flash compatibility for vLLM.

Xing4.1-Flash checkpoints are DeepSeek-V3.2 (DSA) models that share one
indexer across every four layers (``indexer_types``). They ship a custom
``model_type`` (``"xing4_1_flash"``) and architecture name
(``"Xing4_1FlashForCausalLM"``) whose ``auto_map`` points at model files that
do not exist in the checkpoint.

The in-tree ``DeepseekV32ForCausalLM`` implementation already handles shared
indexers (``compute_skip_topk_layers``) and MTP drafts, so this module only
contributes the compatibility layers:

- ``model_type`` recognition (``_CONFIG_REGISTRY`` entry backed by
  :class:`Xing4_1FlashConfig`, which normalizes the config to
  ``deepseek_v32`` / ``DeepseekV32ForCausalLM``);
- ``xing4_1_flash`` and ``xing4_0`` names for the Xing-family reasoning and
  tool-call parsers (shared implementations in ``parsers/``);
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

MODEL_TYPE = "xing4_1_flash"
TESTED_VLLM = "2e09247c2d7b6b97d13af6e71a85bf8d1271deb6"

# Parser registry names. ``xing4_0`` keeps existing serving configs (e.g.
# ``--tool-call-parser xing4_0``) working when only this entry point is
# allowlisted; ``xing4_1_flash`` is the forward-looking name.
PARSER_NAME = "xing4_1_flash"
PARSER_ALIAS = "xing4_0"
_PARSER_NAMES = (PARSER_NAME, PARSER_ALIAS)


def _register_config() -> None:
    """Expose Xing4.1-Flash through vLLM's model-type registry.

    The registered class subclasses ``DeepseekV3Config`` and normalizes the
    loaded config to ``model_type="deepseek_v32"`` and
    ``architectures=["DeepseekV32ForCausalLM"]``, so the in-tree
    DeepSeek-V3.2 implementation, MTP path, tokenizer/renderer defaults and
    config hooks apply without further patches.
    """
    from vllm_xing4_plugin.xing4_1.flash_config import Xing4_1FlashConfig

    registry.register_config_class(MODEL_TYPE, Xing4_1FlashConfig)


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


def register() -> None:
    """Register Xing4.1-Flash with vLLM's ``vllm.general_plugins``."""
    import vllm

    _register_config()
    _register_reasoning_parser()
    _register_tool_parser()
    patches.patch_default_thinking(_PARSER_NAMES)
    patches.patch_query_only_rope()
    logger.info(
        "vllm-xing4-plugin[xing4_1_flash]: registered support for model_type "
        "%s (tested against vLLM commit %s, running %s, parsers: %s)",
        MODEL_TYPE,
        TESTED_VLLM,
        vllm.__version__,
        f"{PARSER_NAME}/{PARSER_ALIAS}",
    )
