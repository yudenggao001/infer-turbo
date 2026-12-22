# SPDX-License-Identifier: Apache-2.0
"""Ascend paged FIA with an uncompressed per-request tree mask (BSH)."""
from dataclasses import dataclass

import torch
import torch_npu


@dataclass(frozen=True)
class Provider:
    name: str
    batch: int
    packed: bool

    def resolve(self, metadata):
        layer = metadata[self.name]
        assert len(layer.seq_lens_list) == self.batch
        return dict(actual_seq_lengths=[6] * self.batch,
                    actual_seq_lengths_kv=layer.seq_lens_list,
                    **({} if self.packed else {"block_table":layer.block_tables}))


def patch_attention(runtime):
    from vllm_ascend.attention import attention_v1 as att
    cls = att.AscendAttentionBackendImpl
    old = cls.full_graph_fia

    def capture(self, query, key, value, attn_metadata, output, layer=None):
        if att._EXTRA_CTX.is_draft_model:
            return old(self, query, key, value, attn_metadata, output, layer)
        n = len(attn_metadata.actual_seq_lengths_q)
        if n == 0 or query.shape[0] != 6 * n:
            return old(self, query, key, value, attn_metadata, output, layer)
        k, v, block_size, table, lengths = self._get_fia_params(key, value, attn_metadata)
        assert table is not None and not self.use_bnsd_kv_cache and not self.enable_c8_quant
        assert self.sliding_window is None and (self.num_heads,self.num_kv_heads)==(6,1)
        assert query.is_contiguous() and output.is_contiguous()
        # Hybrid caches interleave physical K/V pages. Make both dense page
        # views without copying cache data. V starts one page beyond K.
        if not runtime.attn:
            print("NATIVE backend",self._layer_name,k.shape,k.stride(),v.stride(),block_size,table.shape,
                  query.shape,n,flush=True)
        span = k.shape[1]*k.shape[2]
        ratio = k.stride(0)//span
        assert k.stride(0)==v.stride(0)==ratio*span and ratio>=1 and k[0].is_contiguous()
        if ratio != 1:
            def dense(x):
                return x.as_strided(((len(x)-1)*ratio+1,*x.shape[1:]),(span,x.shape[2],1))
            k,v = dense(k),dense(v)
            # Never record a multiply of a dummy graph-capture block table.
            # The live table is refreshed before each replay.
            assert ratio == 2 and table.shape[1] <= 640 and table.dtype==torch.int32
            names = list(runtime.attn)
            layer_idx = names.index(self._layer_name) if self._layer_name in names else len(names)
            table = runtime.page_buffers[layer_idx,:table.numel()].view_as(table)
            runtime.tables[n,self._layer_name] = (table,ratio)
        args = dict(query=query.view(n,6,-1),key=k,value=v,block_table=table,
                    atten_mask=runtime.mask[:n],input_layout="BSH",block_size=block_size,
                    actual_seq_lengths=[6]*n,actual_seq_lengths_kv=lengths,
                    num_key_value_heads=1,num_heads=6,scale=self.scale,
                    sparse_mode=0, pre_tokens=att.SWA_INT_MAX,next_tokens=att.SWA_INT_MAX)
        workspace = att.get_capture_resource(
            "specpilot.fia.bsh", lambda: torch_npu._npu_fused_infer_attention_score_get_max_workspace(**args))
        lse = torch.empty(1, dtype=query.dtype,device=query.device)
        att.register_task(torch_npu.npu_fused_infer_attention_score.out,
                          dict(**args,workspace=workspace,out=[output.view(n,6,-1),lse]),
                          Provider(self._layer_name,n,ratio != 1))
        runtime.attn[self._layer_name] = self
        runtime.count(n,"fia")
        return output,n*6

    cls.full_graph_fia = capture
