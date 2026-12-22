"""Messages between the two machines: a JSON header, then the raw bytes of each tensor."""
import json
import socket
import struct

from . import device as _device  # noqa: F401

import torch  # noqa: E402

DTYPES = {"bfloat16": torch.bfloat16, "float32": torch.float32, "int64": torch.int64,
          "int32": torch.int32, "uint8": torch.uint8, "float16": torch.float16,
          "float8_e4m3fn": torch.float8_e4m3fn}
CODECS = ("exact", "fp8")
FP8 = torch.float8_e4m3fn


def encode(name: str, t: torch.Tensor, codec: str) -> dict:
    """fp8: each row (a token's vector) scaled so its largest value is fp8's largest,
    then stored in 1 byte per value. Halves bfloat16; loses about 6% per value."""
    t = t.detach().cpu()  # not every GPU converts to fp8; the bytes go out from here anyway
    if codec == "fp8" and t.is_floating_point() and t.dim() >= 2:
        x = t.float()
        scale = x.abs().amax(-1, keepdim=True).clamp(min=1e-30) / torch.finfo(FP8).max
        return {name: (x / scale).to(FP8), name + "@scale": scale, name + "@dtype": t.dtype}
    return {name: t}


def decode(ts: dict) -> dict:
    out = {}
    for name, t in ts.items():
        if "@" in name:
            continue
        if name + "@scale" in ts:
            t = (t.float() * ts[name + "@scale"]).to(DTYPES[ts[name + "@dtype"]])
        out[name] = t
    return out


def _recv_exact(sock: socket.socket, n: int) -> bytearray:
    buf = bytearray(n)
    view, got = memoryview(buf), 0
    while got < n:
        k = sock.recv_into(view[got:])
        if not k:
            raise ConnectionError("the other machine closed the connection")
        got += k
    return buf


def send(sock: socket.socket, meta: dict, tensors: dict | None = None) -> int:
    """Returns how many bytes were sent."""
    tensors = tensors or {}
    blobs, specs = [], []
    dtypes = {k: v for k, v in tensors.items() if k.endswith("@dtype")}
    meta = {**meta, "_dtypes": {k: str(v).removeprefix("torch.") for k, v in dtypes.items()}} if dtypes else meta
    for name, t in tensors.items():
        if name in dtypes:
            continue
        t = t.detach().contiguous().cpu()
        specs.append({"name": name, "dtype": str(t.dtype).removeprefix("torch."), "shape": list(t.shape)})
        blobs.append(t.reshape(-1).view(torch.uint8).numpy().tobytes() if t.numel() else b"")
    for s, b in zip(specs, blobs):
        s["bytes"] = len(b)
    head = json.dumps({**meta, "_tensors": specs}).encode()
    sock.sendall(struct.pack("!Q", len(head)) + head)
    for b in blobs:
        sock.sendall(b)
    return 8 + len(head) + sum(map(len, blobs))


def recv(sock: socket.socket, raw: bool = False) -> tuple[dict, dict]:
    """raw: leave fp8 tensors encoded, for passing them on unchanged."""
    (n,) = struct.unpack("!Q", _recv_exact(sock, 8))
    meta = json.loads(_recv_exact(sock, n))
    tensors = {}
    meta["_wire_bytes"] = 8 + n + sum(s["bytes"] for s in meta["_tensors"])  # as sent, before decoding
    for s in meta.pop("_tensors"):
        buf = _recv_exact(sock, s["bytes"])
        t = torch.frombuffer(buf, dtype=torch.uint8) if s["bytes"] else torch.empty(0, dtype=torch.uint8)
        tensors[s["name"]] = t.view(DTYPES[s["dtype"]]).reshape(s["shape"])
    tensors.update(meta.pop("_dtypes", {}))
    return meta, tensors if raw else decode(tensors)
