"""On-device fork correctness, unrelated-lane isolation, one paged commit."""
import os
import unittest
import torch, torch_npu, xllm_ops
from infer_turbo.worker.native_kernel import launch, Commit

torch.npu.set_device(0)
torch.manual_seed(842)
torch.set_num_threads(1)
xllm_ops.initialize()
D=torch.device("npu:0")
bf=torch.bfloat16
def arr(*shape):
    return torch.randn(*shape,dtype=bf).to(D)
def idx(t):
    return torch.tensor(t,dtype=torch.int32,device=D)

@torch.inference_mode()
def compare(n):
    p=[(r+1)%5 for r in range(n)]
    inputs=[arr(6*n,*shape) for shape in [(2560,),(12,128),(12,),(12,)]]
    slots=6*n+2
    cv=arr(slots,8*2560+64)
    hs=arr(slots,196608+64)*0.01
    w=arr(4,2560)
    alog,bias=torch.randn(12).to(D),torch.randn(12).to(D)
    norm=arr(128)
    pages=(torch.randperm(n*6)+1).view(n,6)
    acc=idx([1+r%6 for r in range(n)])
    pages_dev=pages.int().to(D)
    starts=idx(list(range(0,6*n+1,6)))

    def banks():
        return (cv.clone()[:,32:-32].view(slots,8,2560),
                hs.clone()[:,32:-32].view(slots,12,128,128))
    out=torch.full_like(inputs[1],0.0)
    tree=banks()
    def run(parents):
        launch(inputs,(w,tree[0],alog,bias,tree[1],norm),pages_dev,starts,acc,parents,out)
    def ref(inp):
        c,s=banks()
        target=torch.empty_like(out)
        xllm_ops.mega_gdn_paged_decode(*inp,w,c,alog,bias,s,pages_dev,starts,acc,norm,
                                       global_null=True,out=target)
        return target,c,s
    plain,cp,hp=ref(inputs)
    run(idx([4]*n))
    diff=(out.float()-plain.float()).abs().max().item()
    print('primary max',n,diff,flush=True)
    torch.testing.assert_close(out.cpu().float(),plain.cpu().float(),rtol=0.02,atol=0.02)
    tree=banks()
    run(idx(p))
    alt=[x.clone() for x in inputs]
    for r,d in enumerate(p):
        for x in alt:
            x[6*r+d+1].copy_(x[6*r+5])
    expected,ca,ha=ref(alt)
    a=out.cpu().float().view(n,6,-1)
    oracle=expected.cpu().float().view(n,6,-1)[range(n),[i+1 for i in p]]
    err=(a[:,5]-oracle).abs()
    print('leaf max/mean',err.max().item(),err.mean().item(),flush=True)
    torch.testing.assert_close(a[:,:5],plain.cpu().float().view(n,6,-1)[:,:5],rtol=0.02,atol=0.02)
    torch.testing.assert_close(a[:,5],oracle,rtol=0.07,atol=0.04)
    kv=arr(2,64,1,256)
    val=arr(2,64,1,256)
    before=kv.cpu().clone(),val.cpu().clone()
    ids=[d+1 if d<4 and r%3!=2 else -1 for r,d in enumerate(p)]
    commit=Commit([("g",True,*tree),("a",False,kv,val)],D)
    unchanged=tree[1].cpu().clone()
    c0=tree[0].cpu().clone()
    commit.move(torch.stack([pages_dev.flatten()]*2),idx(ids))
    for r,d in enumerate(ids):
        if d<0:continue
        slot=pages[r,d].item()
        leaf=pages[r,5].item()
        unchanged[slot]=unchanged[leaf].clone()
        c0[pages[r,0],d+2]=c0[pages[r,0],7].clone()
        for t in before:
            t.view(-1,256)[slot]=t.view(-1,256)[leaf].clone()
        torch.testing.assert_close(tree[1][slot].cpu().float(),ha[slot].cpu().float(),rtol=.05,atol=.018)
        assert torch.equal(c0[pages[r,0],:d+3],ca[pages[r,0],:d+3].cpu())
    for x,y in zip((*tree,kv,val),(c0,unchanged,*before)):
        assert torch.equal(x.cpu(),y)
    print('commit PASS',n,flush=True)

class TestGDN(unittest.TestCase):
    def test_forks(self):
        for batch in (1, 5, 8):
            compare(batch)


if __name__ == "__main__":
    unittest.main()
