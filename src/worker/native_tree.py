# SPDX-License-Identifier: Apache-2.0
"""Experimental DSpark5 native tree adapter for V2, one worker per process."""
from collections import Counter
import torch

from .native_fia import patch_attention
from .native_kernel import Commit, launch, library, scratch, plan, prepare, finish
from .native_policy import patch_proposer


class Runtime:
    def __init__(self):
        self.attn = {}
        self.tables = {}
        self.captures = Counter()
        self.commit = None
        self.fixture = None

    def setup(self, spec):
        import os
        self.pool = int(os.getenv("SPECPILOT_POOL", "1"))
        self.local = int(os.getenv("SPECPILOT_LOCAL", "1"))
        self.mode = int(os.getenv("SPECPILOT_LINEAR", "0"))
        assert self.mode in (0,1) and self.pool in (0,1)
        dev = spec.device
        library()
        scratch(dev)
        def tensor(*shape):
            return torch.zeros(shape, dtype=torch.int32, device=dev)
        spec._nodes = tensor(spec.max_num_reqs,16)
        spec._by_slot = tensor(spec.max_num_reqs,16)
        self.page_buffers = tensor(16,5120)
        self.parent = tensor(8,16)
        self.parent[:,6].fill_(35)
        self.parent[:,7].fill_(6)
        self.previous = tensor(8,16).fill_(-1)
        self.select = torch.arange(48,device=dev)
        self.mask = torch.zeros((8,1,6,75808), dtype=torch.bool, device=dev)
        self.aliases = {}
        self.names = ["requests","branches","wins","stale","trimmed","nested","extension",
                      "extended_wins","projected","accepted_with_bonus","linear","fork_count","moved","main4"]
        self.names += ["reserved0","reserved1"]+["donor"+str(j) for j in range(8)]
        self.counts = tensor(24)
        self.stats = Counter()
        spec.native_stats = self.read
        self.checked = set()

    def read(self):
        return {**self.stats, "replays":self.stats["graphs"]-self.stats["batches"],
                **dict(zip(self.names,self.counts.cpu().tolist()))}

    def count(self,n,key):
        self.captures[n,key] += 1

    def bind(self,r,n):
        if self.commit is None:
            ctx = r.vllm_config.compilation_config.static_forward_context
            gdn = [(k,True,*l.kv_cache) for k,l in ctx.items() if hasattr(l,"_mega_gdn_prefill_rows")]
            kv = [(k,False,l.key_cache,l.value_cache) for k,l in self.attn.items()]
            print("NATIVE capture",self.captures,"banks",len(gdn),len(kv),flush=True)
            assert len(gdn)==48 and len(kv)==16
            self.commit = Commit(gdn+kv,self.mask.device)
        assert self.captures[n,"gdn"]==48 and self.captures[n,"fia"]==16

    def begin(self,r,b):
        from vllm_ascend.ops.rotary_embedding import update_cos_sin
        n=b.num_reqs
        self.bind(r,n)
        meta=r.model_state.attn_metadata
        tables=[meta[k].block_tables for k in self.attn]
        keys=tuple(t.data_ptr() for t in tables)
        if self.aliases.get(n,(None,))[0]!=keys:
            assert all(t.dtype==torch.int32 and t.is_contiguous() and t.shape==tables[0].shape
                       and t.device==self.parent.device and self.tables[n,k][0].shape==t.shape
                       for k,t in zip(self.attn,tables))
            self.aliases[n]=(keys,torch.tensor(keys,dtype=torch.int64,device=self.parent.device),tables)
        info=r.speculator._by_slot.index_select(0,b.idx_mapping.long())
        trim=int(self.pool and n>=4 and not self.mode)
        mode=self.mode
        if self.fixture:
            info,mode=self.fixture.begin(b,info)
            trim=0
        buf=self.parent[:n]
        plan(info,b.input_ids,b.positions,buf,self.select,trim,mode)
        prepare(buf,b.seq_lens[:n].int(),self.mask[:n],self.previous,
                self.aliases[n][1],self.page_buffers,tables[0].shape[1],2)
        rope = r.model_state.rope_state
        if rope is not None:
            mp=rope.get_positions(n*6)
            mp[:,4::6].copy_(mp[:,::6]+(b.positions[4::6]-b.positions[::6])[None,:])
            mp[:,5::6].copy_(mp[:,::6]+(b.positions[5::6]-b.positions[::6])[None,:])
        update_cos_sin(b.positions)
        return trim

    def predict(self, model, h):
        if not self.local:
            return model.compute_logits(h).argmax(-1).int()
        from vllm.distributed.parallel_state import get_tp_group
        tp=get_tp_group()
        logits=model.compute_logits_local(h)
        assert tp.world_size==4 and logits.shape==(len(h),62080)
        ids=logits.argmax(-1,keepdim=True)
        values=logits.gather(1,ids).float()
        pair=torch.cat((values,ids.float()+tp.rank_in_group*62080),1)
        best=tp.all_gather(pair,dim=0).view(4,len(h),2)
        index=best[:,:,0].T.contiguous().argmax(1,keepdim=True)
        pred=best[:,:,1].T.contiguous().gather(1,index).flatten().int()
        if len(h) not in self.checked or self.fixture:
            ref=model.compute_logits(h)
            assert torch.equal(pred,ref.argmax(-1).int()),"TP top1 mismatch"
            if self.fixture: self.fixture.record(h,ref)
            self.checked.add(len(h))
        return pred

    def sample(self,r,b,hidden,aux,trim):
        from vllm.v1.worker.gpu.sample.output import SamplerOutput
        n=b.num_reqs
        h=hidden.index_select(0,self.select[:6*n-trim]) if trim else hidden[:6*n]
        pred=self.predict(r.model,h)
        states=[hidden,*(aux or [])]
        if not self.stats["batches"]:
            print("FLEX shapes",[(t.shape,t.dtype,t.stride()) for t in states],b.positions.dtype,
                  b.input_ids.dtype,flush=True)
        maps=self.commit.collect(r.model_state.attn_metadata,n)
        if self.fixture: pred=self.fixture.force(self.parent[:n],pred)
        ids,counts,rejected=finish(self.commit,maps,self.parent[:n],pred,self.counts,
                                    b.input_ids,b.positions,states)
        if self.fixture:self.fixture.verify(ids,counts)
        self.stats["batches"]+=1
        self.stats["rows"]+=n*6
        self.stats["gdn_calls"]+=48
        self.stats["fia_calls"]+=16
        return SamplerOutput(ids,None,None,counts,rejected),counts,rejected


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
