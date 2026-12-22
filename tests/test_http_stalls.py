import json

from qwen_engine.model import Model, Runner
from qwen_engine.scheduler import Request
from tests.http_stalls import ObservedDispatch, ObservedScheduler
from tests.tiny import tiny


def test_decode_stalled_by_prefill(tmp_path, capsys):
    model = Model(tiny(tmp_path, mtp=True), slots=2, max_length=64, draft=3)
    q = ObservedScheduler(ObservedDispatch(Runner(model)), 8)
    first, second = Request([7, 8], 11, True), Request([5, 6, 7, 8, 9], 1, True)
    q.incoming.put(first)
    q.step()
    q.incoming.put(second)
    for _ in range(15):
        q.step()
        if not q.live:
            break
    assert not q.live
    lines = capsys.readouterr().out.splitlines()
    a, b = [json.loads(line[6:]) for line in lines if line.startswith("Waits ")]
    assert a["output_tokens"] == 1 and a["tpot_ms"] is None
    assert a["prefill_calls"] == a["decode_calls"] == 0
    assert b["output_tokens"] == 11 and b["prefill_calls"] == 1
    assert b["first_to_last_ms"] >= b["prefill_wait_ms"] + b["decode_ms"]
    assert b["prefill_wait_ms"] > 0 and b["decode_ms"] > 0
    assert not ({"id", "ids", "prompt", "token_ids"} & b.keys())
