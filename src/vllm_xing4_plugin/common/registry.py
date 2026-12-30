# SPDX-License-Identifier: Apache-2.0
"""Helpers to register Xing4 model types, configs and parsers with vLLM."""

from __future__ import annotations

from collections.abc import Iterable

DEEPSEEK_V3_CONFIG = "DeepseekV3Config"


def register_config_name(
    model_types: Iterable[str],
    config_name: str = DEEPSEEK_V3_CONFIG,
) -> None:
    """Map ``model_type`` values to a lazily resolved Transformers config name."""
    from vllm.transformers_utils.config import _CONFIG_REGISTRY

    for model_type in model_types:
        _CONFIG_REGISTRY[model_type] = config_name


def register_config_class(
    model_type: str,
    config_cls: type,
    config_name: str | None = None,
) -> None:
    """Map a ``model_type`` to a plugin-defined Transformers config class.

    The class is exposed through ``vllm.transformers_utils.configs`` and
    referenced by name so both string-only and class-aware
    ``_CONFIG_REGISTRY`` implementations resolve it.
    """
    from vllm.transformers_utils import configs as vllm_configs
    from vllm.transformers_utils.config import _CONFIG_REGISTRY

    name = config_name or config_cls.__name__
    setattr(vllm_configs, name, config_cls)
    _CONFIG_REGISTRY[model_type] = name


def register_reasoning_parser(
    names: Iterable[str],
    module_path: str,
    class_name: str,
) -> None:
    """Register lazy reasoning-parser modules under the given names."""
    from vllm.reasoning.abs_reasoning_parsers import ReasoningParserManager

    for name in names:
        ReasoningParserManager.register_lazy_module(
            name=name,
            module_path=module_path,
            class_name=class_name,
        )


def register_tool_parser(
    names: Iterable[str],
    module_path: str,
    class_name: str,
) -> None:
    """Register lazy tool-call parser modules under the given names.

    If an upstream parser was already resolved (eager cache) under a name,
    drop it so this lazy registration takes effect.
    """
    from vllm.tool_parsers.abstract_tool_parser import ToolParserManager

    for name in names:
        ToolParserManager.tool_parsers.pop(name, None)
        ToolParserManager.register_lazy_module(
            name=name,
            module_path=module_path,
            class_name=class_name,
        )
