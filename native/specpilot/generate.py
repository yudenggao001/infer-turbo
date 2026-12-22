from pathlib import Path
import sys,shutil,hashlib
p=Path(sys.argv[1])
shutil.copyfile(p/'mega_gdn_mtp_decode_opt_kernel.h','mega_gdn_mtp_decode_opt_kernel.h')
s=(p/'mega_gdn_paged_decode_kernel.h').read_text()
assert 'RunPagedFusedQkGroup' in s
s='\n'.join(s.splitlines()[:817])+'\n}\n#endif\n'
def edit(a,b):
    global s
    assert s.count(a)==1, a
    s=s.replace(a,b)
edit('const int32_t* writeSlots,','const int32_t* writeSlots, int32_t forkParent, __gm__ float* forkState,')
edit('wSlots, stateSlots, globalNull);','wSlots, forkParent, branchScratch + (bIdx*NV+hv)*kSsmElems, stateSlots, globalNull);')
edit('int32_t runtimeQ,','int32_t runtimeQ, __gm__ int32_t* parents, __gm__ float* branchScratch,')
edit('const int32_t rSsmSlot = activeRSsm[ab];','''const int32_t rSsmSlot = activeRSsm[ab];
    const int32_t candidate = parents[bIdx];
    const int32_t forkParent = (qLen == 6 && candidate >= 0 && candidate < 4) ? candidate : 4;''')
edit('    // Step 1: pred', '''    // Restore this head's unrounded fork state. Keep the ordinary paged
    // checkpoints untouched for native acceptance and next-step alignment.
    if (t == 5 && forkParent < 4) {
      pipe_barrier(PIPE_ALL);
      LoadState16K<float>(hSrc, forkState);
      set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
      wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
    }
    // Step 1: pred''')
edit('    const bool isLast    = (t == qLen - 1);','''    if (forkParent < 4 && t == forkParent) {
      set_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
      wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
      copy_ubuf_to_gm(forkState, hDst, 0, 1, 2048, 0, 0);
      pipe_barrier(PIPE_ALL);
    }
    const bool isLast    = (t == qLen - 1);''')
edit('        __ubuf__ float* in0  = convInFp32 + ct * rowElems;', '''        __ubuf__ float* in0  = convInFp32 + ct * rowElems;
        __ubuf__ float* leaf = in0 + 3 * rowElems;
        if (t0 + ct == 5 && forkParent < 4) {
          // Only for NK=4, NV=12. The 5 current + 3 parent rows fit 22 KiB.
          in0 = convInFp32 + 5 * rowElems;
          vconv_bf162f32(in0, convInBf16 + (forkParent + 1) * rowElems,
                         static_cast<uint8_t>(3 * tilesPerGrp * 2), 1, 1, 8, 4);
          pipe_barrier(PIPE_V);
        }''')
edit('convWFp32 + 3 * rowElems, in0 + 3 * rowElems,','convWFp32 + 3 * rowElems, leaf,')
Path('tree_paged.h').write_text(s)
