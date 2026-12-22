# SPDX-License-Identifier: Apache-2.0
import unittest
import torch
from infer_turbo.worker.native_policy import allocate, tree_mask, choose, compact, select_chain


class TestNativeTree(unittest.TestCase):
    def test_mask(self):
        # All fork points and the straight chain in one heterogeneous batch.
        lengths = torch.tensor([6,13,35,18,60],dtype=torch.int32)
        m = tree_mask(torch.arange(64)[None,None,:],lengths,torch.arange(5),torch.arange(6)[None,None,:])
        for i in range(5):
            for j in range(6):
                base = lengths[i].item()-6
                visible = set(range(base+j+1)) if j<5 else set(range(base+i+1))|{base+5}
                self.assertEqual(set((~m[i,0,j]).nonzero().flatten().tolist()),visible)

    def test_greedy(self):
        # Exhaust all 32 match patterns, 4 fork depths, the chain and both bonus cases.
        inputs, predictions, parents, desired = [],[],[],[]
        for p in range(5):
            path = [9,1,2,3,4,5]
            for pattern in range(32):
                for alt in [False,True]:
                    y = [t if (pattern>>i)&1 else (5 if alt and i==p else 77)
                         for i,t in enumerate(path[1:])] + [99]
                    result, node, moved = [],0,-1
                    while True:
                        token=y[node]
                        result.append(token)
                        if node< (5 if p==4 else 4) and token==path[node+1]:
                            node+=1
                        elif node==p and p<4 and token==5:
                            node=5
                            moved=p+1
                        else:
                            break
                    desired.append((result,moved))
                    inputs.append(path)
                    predictions.append(y)
                    parents.append(p)
        out,n,d=choose(torch.tensor(inputs),torch.tensor(predictions),
                       torch.tensor(parents),torch.arange(6,dtype=torch.int32))
        for i,(expected,slot) in enumerate(desired):
            self.assertEqual(out[i,:n[i]].tolist(),expected)
            self.assertEqual(n[i].item(),len(expected))
            self.assertEqual(d[i].item(),slot)

    def test_compaction(self):
        before=torch.arange(24*11).reshape(24,11)
        after=before.clone()
        compact(after,torch.tensor([1,-1,4,-1]),4)
        before[[1,16]]=before[[5,17]]
        self.assertTrue(torch.equal(after,before))

    def test_budget(self):
        g=torch.tensor([[10.,10.,10.,10.,10.],[0.,2.,2.,2.,1.],
                        [8.,0.,2.,2.,1.],[8.,8.,0.,2.,1.],[8.,8.,8.,0.,1.]])
        self.assertEqual(allocate(g).tolist(),[4,0,1,2,3])

    def test_distinct(self):
        base = torch.zeros(2,5,128)
        base[:,:,:2]=torch.tensor([4.,3.])
        state=(torch.zeros(128,1),torch.zeros(128,1),torch.arange(128),torch.arange(32).repeat(128,1))
        a,b,g=select_chain(base,torch.zeros(2),*state,branches=True)
        self.assertTrue(torch.all(a==0) and torch.all(b==1) and torch.all(g==1))


if __name__=="__main__":
    unittest.main()
