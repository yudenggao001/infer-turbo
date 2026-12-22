# SPDX-License-Identifier: Apache-2.0
"""Experimental DSpark5 native tree adapter for V2, one worker per process."""
from collections import Counter
import torch

from .native_fia import patch_attention
from .native_kernel import Commit, launch, library, scratch
from .native_policy import choose, compact, patch_proposer, tree_mask


class Runtime:
    def __init__(self):
        self.attn = {}
        self.tables = {}
        self.captures = Counter()
        self.commit = None

    def setup(self, spec):
        dev = spec.device
        library()
        scratch(dev)
        def tensor(*shape):
            return torch.zeros(shape, dtype=torch.int32, device=dev)

        spec._nodes = tensor(spec.max_num_reqs, 7)
        spec._by_slot = tensor(spec.max_num_reqs, 7)
        self.page_buffers = tensor(16,8*640)
        self.parent = tensor(8).fill_(4)
        self.mask = torch.zeros((8,1,6,75808), dtype=torch.bool, device=dev)
        self.cols = torch.arange(75808,dtype=torch.int32,device=dev)[None,None,:]
        self.index = torch.arange(6,dtype=torch.int32,device=dev)
        self.names = ["requests","branches","wins","tail_blocked","stale"] + [
            prefix + str(i) for prefix in ("plan","win") for i in range(4)]
        self.counts = tensor(len(self.names))
        self.stats = Counter()
        spec.native_stats = self.read

    def read(self):
        return {**self.stats, "replays":self.stats["graphs"]-self.stats["batches"], **dict(zip(self.names,self.counts.cpu().tolist()))}

    def count(self,n,key):
        self.captures[n,key] += 1

    def bind(self,r,n):
        if self.commit is None:
            ctx = r.vllm_config.compilation_config.static_forward_context
            gdn = [(k,True,*l.kv_cache) for k,l in ctx.items() if hasattr(l,"_mega_gdn_prefill_rows")]
            kv = [(k,False,l.key_cache,l.value_cache) for k,l in self.attn.items()]
            print("NATIVE capture",self.captures,"banks",len(gdn),len(kv),flush=True)
            assert len(gdn) == 48 and len(kv) == 16
            self.commit = Commit(gdn+kv, self.mask.device)
        assert self.captures[n,"gdn"] >= 48 and self.captures[n,"fia"] >= 16

    def begin(self,r,b):
        from vllm_ascend.ops.rotary_embedding import update_cos_sin
        n = b.num_reqs
        self.bind(r,n)
        for name in self.attn:
            if (n,name) in self.tables:
                buf,ratio = self.tables[n,name]
                torch.mul(r.model_state.attn_metadata[name].block_tables,ratio,out=buf)
        view = b.input_ids[:n*6].view(n,6)
        info = r.speculator._by_slot.index_select(0,b.idx_mapping.long())
        stale = (info[:,:5] != view[:,1:]).any(dim=1)
        parent = torch.where(stale,4,info[:,5])
        self.parent[:n].copy_(parent)
        view[:,5].copy_(torch.where(parent < 4,info[:,6],view[:,5]))
        self.mask[:n].copy_(tree_mask(self.cols,b.seq_lens[:n].int(),parent,self.index[None,None,:]))
        pos = b.positions[:n*6].view(n,6)
        pos[:,5].copy_(pos[:,0] + parent.long()+1)
        rope = r.model_state.rope_state
        if rope is not None:
            mp = rope.get_positions(n*6)
            mp[:,5::6].copy_(mp[:,::6] + parent.long()[None,:]+1)
        update_cos_sin(b.positions)
        return stale, info[:,4]

    def sample(self,r,b,hidden,aux,decision):
        stale, last_primary = decision
        from vllm.v1.worker.gpu.sample.output import SamplerOutput
        n = b.num_reqs
        tokens = b.input_ids[:6*n].view(n,6)
        parent = self.parent[:n]
        logits = r.model.compute_logits(hidden[b.logits_indices])
        assert logits.shape[0] == 6*n
        predictions = logits.argmax(-1).view(n,6).int()
        ids, counts, dst = choose(tokens,predictions,parent,self.index)
        branched = parent < 4
        lost = branched & (predictions[:,:4] == tokens[:,1:5]).all(1) & (predictions[:,4]==last_primary)
        self.commit(r.model_state.attn_metadata, dst)
        for tensor in [hidden, *(aux or [])]:
            compact(tensor,dst,n)
        compact(b.input_ids,dst,n)
        # DFlash context and the scheduler consume contiguous logical positions.
        pos = b.positions[:n*6].view(n,6)
        pos[:,5].copy_(pos[:,0]+5)
        hit = dst >= 0
        counters = [torch.ones_like(parent),branched,hit,lost,stale]
        counters.extend(parent==i for i in range(4))
        counters.extend(hit & (parent==i) for i in range(4))
        self.counts.add_(torch.stack([t.int() for t in counters],0).sum(1,dtype=torch.int32))
        self.stats["batches"] += 1
        self.stats["rows"] += n*6
        self.stats["gdn_calls"] += 48
        self.stats["fia_calls"] += 16
        rejected = 6-counts
        output = SamplerOutput(ids,None,None,counts,rejected)
        return output,counts,rejected


def install():
    from vllm_ascend.worker.v2.aclgraph_utils import ModelAclGraphManager as Graph
    from vllm_ascend.worker.v2.model_runner import NPUModelRunner as Runner
    from vllm_ascend.worker.v2.spec_decode.dspark.speculator import AscendDSparkSpeculator as C
    from infer_turbo.ops import mega_gdn

    if getattr(C,"_native_installed",False):
        return
    rt = Runtime()
    patch_proposer(C,rt.setup)
    patch_attention(rt)
    old_prepare, old_graph, old_sample = Runner.prepare_inputs,Graph.run_fullgraph,Runner.sample
    old_decode = mega_gdn._launch_decode
    old_add = Runner.add_requests

    def add(self,scheduler_output):
        for req in scheduler_output.scheduled_new_reqs:
            p = req.sampling_params
            if (p is None or p.temperature != 0 or p.repetition_penalty != 1
                    or p.frequency_penalty or p.presence_penalty or p.min_tokens
                    or p.logprobs is not None or p.prompt_logprobs is not None
                    or p.logit_bias or p.allowed_token_ids or p.bad_words
                    or p.structured_outputs is not None):
                raise ValueError("native tree only supports unconstrained greedy evaluation")
        return old_add(self,scheduler_output)

    def decode(ops,inputs,state,pages,starts,accepted,out,buffers):
        if (pages.shape[1]==6 and accepted is not None and torch.npu.is_current_stream_capturing()
                and inputs[0].shape[0] == len(pages)*6):
            rt.count(len(pages),"gdn")
            launch(inputs,state,pages,starts,accepted,rt.parent,out)
        else:
            old_decode(ops,inputs,state,pages,starts,accepted,out,buffers)

    def prepare(self,*args,**kwargs):
        b = old_prepare(self,*args,**kwargs)
        self._native_batch = b
        self._native_tx = None
        return b

    def graph(self,desc):
        r = self.model_runner
        b = getattr(r,"_native_batch",None)
        r._native_batch = None
        if getattr(r,"_native_tx",None) is not None:
            raise RuntimeError("second target graph before tree commit")
        if b is None or not isinstance(r.speculator,C):
            return old_graph(self,desc)
        n = b.num_reqs
        assert (0 < n <= 8 and b.num_draft_tokens == n*5 and b.num_tokens == n*6
                and desc.num_tokens == n*6 and (b.num_scheduled_tokens==6).all()
                and not b.has_prefill and not b.has_structured_output_reqs)
        assert r.dp_size==1 and r.pp_handler is None and r.pcp_manager is None
        stale = rt.begin(r,b)
        rt.stats["graphs"] += 1
        output = old_graph(self,desc)
        r._native_tx = (b,output[1] if isinstance(output,tuple) else None,stale)
        return output

    def sample(self,hidden_states,input_batch,grammar_output):
        item = getattr(self,"_native_tx",None)
        self._native_tx = None
        if item is None:
            return old_sample(self,hidden_states,input_batch,grammar_output)
        b,aux,stale = item
        assert b is input_batch and grammar_output is None
        return rt.sample(self,b,hidden_states,aux,stale)

    Runner.add_requests = add
    Runner.prepare_inputs = prepare
    Graph.run_fullgraph = graph
    Runner.sample = sample
    mega_gdn._launch_decode = decode
    C._native_installed = True
