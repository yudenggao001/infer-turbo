# SPDX-License-Identifier: Apache-2.0
"""Select the plugin LM head while the standard NPU worker loads the model."""

import os

from infer_turbo.ops.vocab_parallel_embedding import TurboParallelLMHead
from infer_turbo.quantization.lm_head.dspark_draft_head import supply_dspark_draft_head
from vllm.model_executor.custom_op import op_registry_oot
from vllm_ascend import utils
from vllm_ascend.ops.vocab_parallel_embedding import AscendParallelLMHead
from vllm_ascend.worker.worker import NPUWorker


class TurboNPUWorker(NPUWorker):
    def load_model(self) -> None:
        if os.getenv("INFER_TURBO_ENABLE_SPECPILOT_NATIVE") == "1":
            from .native_tree import install

            install()
        if (self.vllm_config.additional_config or {}).get("lm_head_quantization") is None:
            return super().load_model()

        # Ascend's worker has registered its custom ops by this point.
        name = "ParallelLMHead"
        ascend_ops = utils.REGISTERED_ASCEND_OPS
        current = op_registry_oot.get(name)
        if current is not AscendParallelLMHead or ascend_ops.get(name) is not AscendParallelLMHead:
            raise RuntimeError(f"infer_turbo expected the standard Ascend {name} registration, got {current!r}.")
        op_registry_oot[name] = ascend_ops[name] = TurboParallelLMHead
        try:
            with supply_dspark_draft_head(self.vllm_config):
                super().load_model()
        finally:
            op_registry_oot[name] = ascend_ops[name] = AscendParallelLMHead
