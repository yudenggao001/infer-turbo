import torch, torch_npu,sys
torch.npu.set_device(0)
torch.manual_seed(7)
B,H,K,D,BS=2,6,1,256,512
lens=[631,1035]
L=75808
bt=torch.tensor([[0,1,2],[3,4,5]],dtype=torch.int32)
q=torch.randn(B,6,H,D).bfloat16()
k=torch.randn(6*BS,D).bfloat16()
v=torch.randn(6*BS,D).bfloat16()
scale=D**-.5
def mask(n,parents):
    j=torch.arange(n)[None,None,:]
    end=torch.tensor(lens)[:,None,None]-6
    future=j>end+torch.arange(6)[None,:,None]
    future[:,5]=(j[:,0]>end[:,0]+torch.tensor(parents)[:,None]) & (j[:,0]<end[:,0]+5)
    return future[:,None].contiguous()
m=mask(L,[0,3])
def ref():
    result=[]
    for i,l in enumerate(lens):
        a=k[3*i*BS:3*i*BS+l].float()
        scores=(q[i].float()@a.T)*scale
        prob=scores.masked_fill(m[i,:,:,:l].transpose(0,1),-torch.inf).softmax(-1)
        result.append(prob@v[3*i*BS:3*i*BS+l].float())
    return torch.stack(result)
target=ref()
layout=sys.argv[1]
mode=int(sys.argv[2])
query=q.view(B,6,H*D) if layout=='BSH' else q.view(6*B,H,D)
if layout=='BSND':query=q
if layout=='BNSD':query=q.transpose(1,2).contiguous()
if mode==3:
    m=torch.triu(torch.ones(2048,2048,dtype=torch.bool),1)
if len(sys.argv)>3 and sys.argv[3]=='3':m=m[:,0]
print('test',layout,mode,m.shape)
opts=dict(atten_mask=m.npu(),actual_seq_lengths=[6,12] if layout=='TND' else [6,6],
          actual_seq_lengths_kv=lens,num_heads=H,num_key_value_heads=K,scale=scale,
          input_layout=layout,sparse_mode=mode,block_size=BS,block_table=bt.npu())
out,lse=torch_npu.npu_fused_infer_attention_score(query.npu(),k.view(6,BS,D).npu(),v.view(6,BS,D).npu(),**opts)
if layout=='BNSD':out=out.transpose(1,2)
err=(out.cpu().float().reshape_as(target)-target).abs()
print('FIA delta',err.amax().item(),err.mean().item(),err.amax((2,3)))
torch.testing.assert_close(out.cpu().float().reshape_as(target),target,atol=.005,rtol=.01)
print('FIA PASS')
