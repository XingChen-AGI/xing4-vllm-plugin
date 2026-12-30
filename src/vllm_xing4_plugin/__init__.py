# SPDX-License-Identifier: Apache-2.0
"""Out-of-tree XingChen Xing4 family support for vLLM.

Each model version registers through its own ``vllm.general_plugins`` entry
point (for example ``xing4_0`` or ``xing4_1_flash``); importing this package
has no side effects and imports only the standard library.
"""
