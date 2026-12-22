# SPDX-License-Identifier: Apache-2.0
"""Ascend 910B4. Six rows, NK=4, NV=12, BF16 FLA layout."""
import ctypes
import os
from functools import lru_cache

import torch


@lru_cache(None)
def library():
    lib = ctypes.CDLL(os.environ["SPECPILOT_SO"])
    ptr = ctypes.c_void_p
    lib.run_gdn.argtypes = [ptr] * 17 + [ctypes.c_int, ctypes.c_int64, ctypes.c_int64, ctypes.c_int]
    lib.run_gdn.restype = None
    lib.run_commit.argtypes = [ptr] * 4 + [ctypes.c_int, ctypes.c_int]
    lib.run_commit.restype = None
    return lib


@lru_cache(None)
def scratch(device):
    # Maximum capacity reused by all layers in a single ordered decode stream.
    return torch.empty((8, 12, 128, 128), dtype=torch.float32, device=device)


def launch(inputs, state, pages, starts, accepted, parents, out):
    q, z, b, a = inputs
    w, conv, alog, bias, ssm, norm = state
    n = pages.shape[0]
    assert 0 < n <= 8 and pages.shape == (n, 6)
    assert q.shape == (n * 6, 2560) and z.shape == (n * 6, 12, 128)
    assert b.numel() == a.numel() == n * 6 * 12 and w.numel() == 10240
    assert conv.shape[1:] == (8, 2560) and ssm.shape == (len(conv), 12, 128, 128)
    assert conv[0].is_contiguous() and ssm[0].is_contiguous()
    assert out.shape == z.shape and out.is_contiguous()
    assert all(t.dtype == torch.bfloat16 for t in (q,z,b,a,w,conv,ssm,norm,out))
    assert alog.dtype == bias.dtype == torch.float32
    assert starts.numel() >= n + 1 and min(accepted.numel(), parents.numel()) >= n
    args = [t.contiguous() for t in (q,z,b,a,w)] + [conv, alog.contiguous(), bias.contiguous(), ssm]
    args += [t.to(torch.int32).contiguous() for t in (pages,starts,accepted)]
    args += [norm.contiguous(), parents, scratch(q.device), out]
    assert parents.is_contiguous() and parents.dtype == torch.int32
    assert all(t.device == q.device for t in args)
    stream = torch.npu.current_stream().npu_stream
    library().run_gdn(stream, *(t.data_ptr() for t in args), n, conv.stride(0), ssm.stride(0), len(conv))


class Commit:
    """One descriptor table for all cache banks. No CPU reads of device slots."""

    def __init__(self, banks, device):
        entries = []
        self.names = []
        self.layout = {}
        self.owners = []
        for name, is_gdn, x, y in banks:
            group = len(self.names)
            self.names.append((name, is_gdn))
            self.owners.extend((x, y))
            assert x.device == y.device == device and x.dtype == y.dtype == torch.bfloat16
            if is_gdn:
                assert x.shape[1:] == (8,2560) and y.shape == (len(x),12,128,128)
                assert x[0].is_contiguous() and y[0].is_contiguous()
                entries.append([y.data_ptr(), y.stride(0), 196608, len(y), group,
                                x.data_ptr(), x.stride(0), 0])
            else:
                for t in (x,y):
                    # LBNHC bank, possibly with a wider stride per token.
                    assert t.ndim == 4 and t.stride(0) % t.stride(1) == 0
                    self.layout[name] = (t.shape[1],t.stride(0)//t.stride(1))
                    width = t.shape[2] * t.shape[3]
                    assert t[0,0].is_contiguous() and width % 16 == 0 and width <= t.stride(1)
                    entries.append([t.data_ptr(), t.stride(1), width, (len(t)-1)*self.layout[name][1]+t.shape[1],
                                    group, 0, 0, 0])
        self.gdn_count = sum(int(gdn) for _,gdn in self.names)
        assert all(gdn == (i < self.gdn_count) for i,(_,gdn) in enumerate(self.names))
        assert len(set(self.layout.values())) <= 1
        self.entries = torch.tensor(entries, device=device, dtype=torch.int64)

    def __call__(self, meta, destinations):
        n = len(destinations)
        arrays = []
        for name, gdn in self.names:
            m = meta[name]
            if gdn:
                v = m.spec_decode_metadata.spec_causal_conv1d.cache_indices
            else:
                v = m.slot_mapping
            arrays.append(v.reshape(-1)[:6*n])
        maps = torch.stack(arrays).int()
        if self.layout:
            size,stride = next(iter(self.layout.values()))
            if stride != size:
                kv = maps[self.gdn_count:]
                kv.add_((kv // size) * (stride-size))
        self.move(maps, destinations)

    def move(self, maps, destinations):
        n = len(destinations)
        assert maps.shape == (len(self.names),6*n) and destinations.shape == (n,)
        assert maps.is_contiguous() and destinations.is_contiguous()
        assert maps.dtype == destinations.dtype == torch.int32
        assert maps.device == destinations.device == self.entries.device
        library().run_commit(torch.npu.current_stream().npu_stream, self.entries.data_ptr(),
                             maps.data_ptr(), destinations.data_ptr(), n, len(self.entries))
