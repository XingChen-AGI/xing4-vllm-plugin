# SPDX-License-Identifier: Apache-2.0
"""Transformers configuration for Xing4.1-Flash checkpoints.

Xing4.1-Flash checkpoints are DeepSeek-V3.2 (DSA) models with cross-layer
shared indexers. They ship a vendor-specific ``model_type``
(``xing4_1_flash``) and architecture name (``Xing4_1FlashForCausalLM``)
whose ``auto_map`` points at model files that are not published in the
checkpoint.

Subclassing ``DeepseekV3Config`` under the vendor ``model_type`` lets vLLM
load the config without remote code, and normalizing to the in-tree
``deepseek_v32`` / ``DeepseekV32ForCausalLM`` names makes every
DeepSeek-V3.2 code path (DSA attention with shared indexers, MTP draft,
tokenizer/renderer defaults and per-architecture config hooks) apply
unchanged. The extra indexer-sharing fields (``indexer_types``,
``index_topk_freq``, ``index_skip_topk_offset``, ``use_index_cache``) are
preserved by ``PretrainedConfig`` as regular attributes.
"""

from transformers import DeepseekV3Config

VENDOR_MODEL_TYPE = "xing4_1_flash"
VENDOR_ARCHITECTURE = "Xing4_1FlashForCausalLM"
CANONICAL_MODEL_TYPE = "deepseek_v32"
CANONICAL_ARCHITECTURE = "DeepseekV32ForCausalLM"


class Xing4_1FlashConfig(DeepseekV3Config):
    model_type = VENDOR_MODEL_TYPE

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.model_type = CANONICAL_MODEL_TYPE
        if self.architectures == [VENDOR_ARCHITECTURE]:
            self.architectures = [CANONICAL_ARCHITECTURE]
