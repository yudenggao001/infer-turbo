"""Single-node ordered control for a TP group. Model tensors still use HCCL."""

import os
import socket
import struct
from tempfile import TemporaryDirectory

import torch
import torch.distributed as dist


class LocalControl:
    """One fixed-width frame per scheduling decision, delivered in order."""

    def __init__(self, size, peers):
        self.frame = struct.Struct(f"<{size}i")
        self.peers = peers
        self.size = size

    @classmethod
    def connect(cls, model, size):
        if not hasattr(socket, "AF_UNIX") or int(os.getenv("LOCAL_WORLD_SIZE", "0")) != model.tp:
            raise ValueError("QWEN_LOCAL_CONTROL requires a single-node TP job with Unix sockets")

        # The private listener exists only during startup. After the last
        # connection the pathname is removed; only connected descriptors live.
        def address(name=None):
            data = torch.zeros(104, dtype=torch.int32, device=model.device)
            if name is not None:
                raw = os.fsencode(name)
                data[: len(raw)].copy_(torch.tensor(list(raw), dtype=data.dtype, device="cpu"))
            dist.broadcast(data, 0)
            return bytes(data.tolist()).rstrip(b"\0")

        if model.rank:
            path = address()
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                sock.connect(path)
            except Exception:
                sock.close()
                raise
            return cls(size, [sock])

        with TemporaryDirectory(prefix="qwen-", dir="/tmp") as folder:
            path = os.path.join(folder, "commands")
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
                listener.bind(path)
                listener.listen(model.tp)
                listener.settimeout(60)
                address(path)
                peers = []
                try:
                    for _ in range(model.tp - 1):
                        peer, _ = listener.accept()
                        peer.setblocking(True)
                        peers.append(peer)
                except Exception:
                    for peer in peers:
                        peer.close()
                    raise
        return cls(size, peers)

    def send(self, values):
        data = self.frame.pack(*values, *([0] * (self.size - len(values))))
        for peer in self.peers:
            peer.sendall(data)

    def receive(self):
        peer = self.peers[0]
        data = b""
        while len(data) < self.frame.size:
            chunk = peer.recv(self.frame.size - len(data))
            if not chunk:
                raise EOFError("TP control connection closed before the next command")
            data += chunk
        return self.frame.unpack(data)

    def close(self):
        for peer in self.peers:
            peer.close()
