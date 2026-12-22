# SPDX-License-Identifier: Apache-2.0
"""Exercise 128-token interleaved K/V pages, a boundary-crossing leaf and 20K."""
import torch,torch_npu
from types import SimpleNamespace as NS
from infer_turbo.worker.native_policy import tree_mask
from infer_turbo.worker.native_kernel import Commit

torch.npu.set_device(0)
torch.manual_seed(125)
torch.set_num_threads(1)
lens = [130, 317, 20482, 629, 20499]
parents = [0,1,2,3,4]
n, bs, heads, dim = len(lens),128,6,256
max_blocks = (max(lens)+bs-1)//bs
pages = torch.randperm(max_blocks*n).view(n,max_blocks).int()
q = torch.randn(n,6,heads,dim).bfloat16()
bank = torch.randn(n*max_blocks,2,bs,1,dim).bfloat16()
x = bank.npu()
k,v=x[:,0],x[:,1]
dense=lambda t:t.as_strided((len(t)*2-1,bs,dim),(bs*dim,dim,1))
mask=tree_mask(torch.arange(75808,device=x.device,dtype=torch.int32)[None,None,:],
               torch.tensor(lens,dtype=torch.int32,device=x.device),
               torch.tensor(parents,dtype=torch.int32,device=x.device),
               torch.arange(6,dtype=torch.int32,device=x.device))
table=pages.npu()*2
opts=dict(atten_mask=mask,actual_seq_lengths=[6]*n,actual_seq_lengths_kv=lens,
          num_heads=heads,num_key_value_heads=1,scale=dim**-.5,input_layout='BSH',
          sparse_mode=0,block_size=bs,block_table=table)
y,_=torch_npu.npu_fused_infer_attention_score(q.view(n,6,-1).npu(),dense(k),dense(v),**opts)
errors=[]
slots=[]
for i,(L,p) in enumerate(zip(lens,parents)):
    a=bank[pages[i].long(),0].reshape(-1,dim)[:L].float()
    b=bank[pages[i].long(),1].reshape(-1,dim)[:L].float()
    prob=(q[i].float()@a.T)*dim**-.5
    for j in range(6):
        if j<5:
            prob[j,:,L-5+j:]=-torch.inf
        else:
            prob[j,:,L-5+p:L-1]=-torch.inf
    ref=prob.softmax(-1)@b
    value=y[i].cpu().float().view(6,heads,dim)
    errors.append((ref-value).abs().max().item())
    torch.testing.assert_close(value,ref,atol=.005,rtol=.01)
    slots.append([int(pages[i,t//bs])*bs+t%bs for t in range(L-6,L)])
move=Commit([("kv",False,k,v)],x.device)
dest=[1,2,3,4,-1]
move({"kv":NS(slot_mapping=torch.tensor(slots,device=x.device,dtype=torch.int32))},
     torch.tensor(dest,device=x.device,dtype=torch.int32))
for ids,d in zip(slots,dest):
    if d>=0:
        t,s=ids[d],ids[5]
        bank[t//bs,:,t%bs]=bank[s//bs,:,s%bs].clone()
assert torch.equal(x.cpu(),bank)
print("interleaved FIA max abs by length",list(zip(lens,errors)))
print("KV page boundary and lane isolation PASS")
