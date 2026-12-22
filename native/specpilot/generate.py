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
edit('const int32_t* writeSlots,','const int32_t* writeSlots, int32_t p4, int32_t p5, __gm__ float* forkState,')
edit('wSlots, stateSlots, globalNull);','wSlots, p4, p5, branchScratch + (bIdx*NV+hv)*2*kSsmElems, stateSlots, globalNull);')
edit('int32_t runtimeQ,','int32_t runtimeQ, __gm__ int32_t* parents, __gm__ float* branchScratch,')
edit('const int32_t rSsmSlot = activeRSsm[ab];','''const int32_t rSsmSlot = activeRSsm[ab];
    const int32_t tag = parents[bIdx * 16 + 6];
    const int32_t p4 = tag & 7;
    const int32_t p5 = (tag >> 3) & 7;''')
edit('    // Step 1: pred', '''    // Restore this head's unrounded fork state. Keep the ordinary paged
    // checkpoints untouched for native acceptance and next-step alignment.
    if ((t == 4 && p4 < 3) || (t == 5 && p5 < 4)) {
      pipe_barrier(PIPE_ALL);
      LoadState16K<float>(hSrc, forkState + (t-4)*16384);
      set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
      wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
    }
    // Step 1: pred''')
edit('    const bool isLast    = (t == qLen - 1);','''    if ((p4 < 3 && t == p4) || (p5 < 4 && t == p5)) {
      set_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
      wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
      copy_ubuf_to_gm(forkState + ((p4 < 3 && t == p4) ? 0 : 16384), hDst, 0, 1, 2048, 0, 0);
      pipe_barrier(PIPE_ALL);
    }
    const bool isLast    = (t == qLen - 1);''')
edit('        __ubuf__ float* in0  = convInFp32 + ct * rowElems;', '''        __ubuf__ float* in0  = convInFp32 + ct * rowElems;
        __ubuf__ float* leaf = in0 + 3 * rowElems;
        const int t = t0+ct;
        if ((t == 4 && p4 < 3) || (t == 5 && (p4 < 3 || p5 < 4))) {
          // The final chunk has room for three gathered history rows.
          int parent = t == 4 ? p4 : p5;
          in0 = convInFp32 + 5 * rowElems;
          for (int k=2; k>=0; --k) {
            vconv_bf162f32(in0+k*rowElems, convInBf16 + (parent+3) * rowElems,
                           rowRep, 1, 1, 8, 4);
            parent = parent == 4 ? p4 : parent-1;
          }
          pipe_barrier(PIPE_V);
        }''')
edit('convWFp32 + 3 * rowElems, in0 + 3 * rowElems,','convWFp32 + 3 * rowElems, leaf,')
# Expose the 12 independent V heads on small batches. All readers must
# finish loading the shared K/Q history before its single owner updates it.
edit('const int32_t totalGroups = activeB * NK;', '''const bool split = coreNum == B*NV && activeB == B;
  const int32_t groups = split ? NV : NK;
  const int32_t totalGroups = activeB * groups;''')
edit('const int32_t ratio = NV / NK;', 'const int32_t ratio = split ? 1 : (NV / NK);')
edit('const int32_t ab     = g / NK;', 'const int32_t ab     = g / groups;')
edit('const int32_t hk     = g % NK;', 'const int32_t hk     = split ? ((g % NV) / (NV/NK)) : g % NK;')
edit('const int32_t hv0    = hk * ratio;', 'const int32_t hv0    = split ? g % NV : hk * ratio;')
edit('    // Write updated convState', '''    if (split) {
      pipe_barrier(PIPE_ALL);
      sync_all();
    }
    // Write updated convState''')
edit('    copy_ubuf_to_gm(csWriteBase + qOff,','    if (!split || hv0 % 3 == 0) copy_ubuf_to_gm(csWriteBase + qOff,')
edit('    copy_ubuf_to_gm(csWriteBase + kOff,','    if (!split || hv0 % 3 == 0) copy_ubuf_to_gm(csWriteBase + kOff,')
Path('tree_paged.h').write_text(s)
