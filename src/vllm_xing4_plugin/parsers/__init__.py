# SPDX-License-Identifier: Apache-2.0
"""Shared output-format parsers for the Xing4 model family.

Parsers describe the text format emitted by the model, not the model weights,
so all Xing4 versions that share the same sentinel-tagged reasoning / tool-call
format reuse these implementations. Model-version entry points register the
parser names (and aliases) they want to expose.
"""

REASONING_PARSER_MODULE = "vllm_xing4_plugin.parsers.reasoning"
REASONING_PARSER_CLASS = "Xing4ReasoningParser"
TOOL_PARSER_MODULE = "vllm_xing4_plugin.parsers.tool_call"
TOOL_PARSER_CLASS = "Xing4ToolParser"
