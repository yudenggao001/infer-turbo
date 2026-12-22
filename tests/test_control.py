"""Local TP control frames and capture-time verification/next-packet construction."""

import socket
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
import torch

from qwen_engine.control import LocalControl
from qwen_engine.graphs import DecodeGraph
from qwen_engine.model import Model, Runner, verify
from qwen_engine.scheduler import Dispatch
from tests.tiny import tiny


def test_fanout_and_stop(monkeypatch):
    monkeypatch.setenv("QWEN_LOCAL_CONTROL", "1")
    peers = [socket.socketpair() for _ in range(3)]
    leader = LocalControl(16, [p[0] for p in peers])
    followers = [LocalControl(16, [p[1]]) for p in peers]
    setup = Mock(side_effect=[leader, *followers])
    monkeypatch.setattr(LocalControl, "connect", setup)
    monkeypatch.setattr(torch.distributed, "broadcast", Mock(side_effect=AssertionError))
    model = SimpleNamespace(
        device=SimpleNamespace(type="npu"), tp=4, layout=SimpleNamespace(slots=4)
    )
    ranks = [SimpleNamespace(model=model, decode=Mock()) for _ in range(4)]
    wrappers = [Dispatch(r) for r in ranks]
    extra = Dispatch(ranks[0])
    assert setup.call_count == 4
    wrappers[0].decode([1, 3, 0])
    extra.decode([0])
    extra.decode([3, 0])
    wrappers[0].stop()
    for d in wrappers[1:]:
        d.follow()
    for r in ranks:
        assert r.decode.call_args_list == [call([1, 3, 0]), call([0]), call([3, 0])]
        assert r._control is None
    assert all(s.fileno() == -1 for p in peers for s in p)


def test_control_short_reads():
    peer = Mock()
    channel = LocalControl(7, [peer])
    cmd = (2, 2, 0, 0, 1, 3, 0)
    frame = channel.frame.pack(*cmd)
    peer.recv.side_effect = [frame[:7], frame[7:17], frame[17:], frame[:1], b""]
    assert channel.receive() == cmd
    with pytest.raises(EOFError):
        channel.receive()


def test_local_control_refuses_multi_host(monkeypatch):
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "2")
    with pytest.raises(ValueError, match="single-node"):
        LocalControl.connect(SimpleNamespace(tp=4), 16)


@pytest.mark.parametrize("steps", [2, 5])
def test_capture_packets(tmp_path, monkeypatch, steps):
    monkeypatch.setenv("QWEN_GRAPH_INPUTS", "1")
    monkeypatch.setenv("QWEN_GRAPH_CHAIN", "1")
    m = Model(tiny(tmp_path, mtp=True), slots=2, draft=5, mtp_steps=steps, max_length=64)
    Runner(m).prefill([0, 1], torch.tensor([[3, 4], [2, 1]]), [0, 0])
    fake = SimpleNamespace(
        graph=lambda *a, **k: nullcontext(), NPUGraph=object, synchronize=lambda: None
    )
    monkeypatch.setattr(torch, "npu", fake, raising=False)
    target = DecodeGraph(m, "target", 2, 6, None, None)
    assert torch.equal(target.verification[0], target.result[1])
    assert torch.equal(target.verification[1], target.b.ids)
    assert verify(target.b.ids, target.result[1]) == verify(None, None, target.verification)
    draft = DecodeGraph(m, "draft", 2, 6, None, None)
    if m.lookup:
        assert draft.next_packet is None
    else:
        assert torch.equal(draft.next_packet[:, 1:], draft.result)
        assert torch.equal(draft.next_packet[:, 0], draft.b.ids[:, 0])


@pytest.mark.parametrize("rows", [[0, 1], [1, 0], [2, 1]])
def test_correction_and_slot_write(tmp_path, rows):
    model = Model(tiny(tmp_path, mtp=True), slots=3, draft=3, max_length=64)
    r = Runner(model)
    r.pending.fill_(31)
    r.pending[rows] = torch.tensor([[7, 8, 9, 11], [12, 13, 14, 15]])
    predicted = torch.tensor([[8, 20, 1, 2], [13, 14, 15, 21]])
    report = torch.stack((predicted, r.pending[rows]))
    next_packet = torch.tensor([[20, 1, 2, 3], [21, 4, 5, 6]])
    target = SimpleNamespace(
        replay=Mock(return_value=(torch.zeros(2, 4, 16), predicted)), verification=report
    )
    draft = SimpleNamespace(replay=Mock(return_value=next_packet[:, 1:]), next_packet=next_packet)
    model.graphs = {("target", 2, 4): target, ("draft", 2, 4): draft}
    assert r.decode(rows) == [[8, 20], [13, 14, 15, 21]]
    assert torch.equal(r.pending[rows], next_packet)
    assert next(r.pending[i].tolist() for i in range(3) if i not in rows) == [31] * 4
