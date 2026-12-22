"""Sending and receiving at the same time over one connection, while computing.

A home connection uploads and downloads at once. One thread sends, one receives,
and the caller computes in between, so the link never waits on the GPU and the
GPU never waits on the link more than it must.
"""
import queue
import socket
import threading

from . import wire

_END = object()


class Duplex:
    """`rsock`: a second connection to receive on, where one can't safely send and
    receive at once (TLS). `raw`: messages come in still encoded, for relaying."""

    def __init__(self, sock: socket.socket, rsock: socket.socket | None = None, raw: bool = False):
        self.sock, self.rsock, self.raw = sock, rsock or sock, raw
        self.sent = self.received = 0  # bytes
        self.out: queue.Queue = queue.Queue()
        self.inbox: queue.Queue = queue.Queue()
        self.failed: BaseException | None = None
        self.sender = threading.Thread(target=self._send_loop, daemon=True)
        self.receiver = threading.Thread(target=self._recv_loop, daemon=True)
        self.sender.start()
        self.receiver.start()

    def _fail(self, e: BaseException):
        self.failed = self.failed or e
        for s in {self.sock, self.rsock}:
            try:
                s.shutdown(socket.SHUT_RDWR)  # wakes up the other thread too
            except OSError:
                pass

    def _send_loop(self):
        while (item := self.out.get()) is not None:
            try:
                self.sent += wire.send(self.sock, *item)
            except BaseException as e:
                self._fail(e)
                return

    def _recv_loop(self):
        try:
            while True:
                meta, ts = wire.recv(self.rsock, self.raw)
                self.received += meta["_wire_bytes"]
                self.inbox.put((meta, ts))
        except BaseException as e:
            self._fail(e)
            self.inbox.put(_END)

    def send(self, meta: dict, tensors: dict | None = None) -> None:
        if self.failed:
            raise ConnectionError(f"connection lost: {self.failed}")
        self.out.put((meta, tensors))

    def recv(self):
        item = self.inbox.get()
        if item is _END:
            self.inbox.put(_END)
            raise ConnectionError(f"connection lost: {self.failed}")
        return item

    def close(self, wait: float = 30):
        """Sends what's queued, then stops sending."""
        self.out.put(None)
        self.sender.join(wait)

    def shut(self):
        """Stops at once, whatever is still queued."""
        self._fail(ConnectionError("closed here"))
        self.close(wait=5)
        for s in {self.sock, self.rsock}:
            try:
                s.close()
            except OSError:
                pass
