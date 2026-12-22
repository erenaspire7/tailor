"""Another machine connects to this one, and lets it run tailor jobs there.

The one-time code is the key to the connection (TLS with a pre-shared key), so
each side proves it knows the code and no certificates are needed. The code is
random and long enough that recording a handshake doesn't help anyone guess it.

After joining, the host says what it wants with one byte: D to measure (one JSON
line each way per request), W to train. For training the joiner opens a second
connection, keyed by a secret sent over the first, and each connection then
carries data one way only: a TLS connection can't safely send and receive from
two threads at once, and training does both all the time.
"""
import base64
import hashlib
import secrets
import socket
import ssl
import time

from .daemon import serve
from .machine import Machine

PORT = 7420
SERVICE = "_tailor._tcp.local."
HANDSHAKE_S = 10


def new_code() -> str:
    c = base64.b32encode(secrets.token_bytes(10)).decode().lower()
    return "-".join(c[i : i + 4] for i in range(0, 16, 4))


def _key(code: str) -> bytes:
    plain = code.lower().replace("-", "").replace(" ", "")
    return hashlib.scrypt(plain.encode(), salt=b"tailor/join/1", n=2**14, r=8, p=1, dklen=32)


def _context(side: int) -> ssl.SSLContext:
    ctx = ssl.SSLContext(side)
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    # Certificates aren't checked, so a certificate must never be enough. In 1.2
    # this cipher can't be used without the key. In 1.3 a stranger could skip the
    # key and offer any certificate instead.
    ctx.minimum_version = ctx.maximum_version = ssl.TLSVersion.TLSv1_2
    ctx.set_ciphers("ECDHE-PSK-CHACHA20-POLY1305")
    ctx.options |= ssl.OP_NO_RENEGOTIATION  # so reading never writes, on the one-way connections
    return ctx


def _keep_alive(s: socket.socket) -> None:
    """Notice within a minute or so if the other machine sleeps or drops off."""
    s.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
    idle = getattr(socket, "TCP_KEEPIDLE", None) or getattr(socket, "TCP_KEEPALIVE", None)
    if idle:
        s.setsockopt(socket.IPPROTO_TCP, idle, 20)
    s.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPINTVL, 10)
    s.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPCNT, 4)
    s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)


class Joined(Machine):
    def __init__(self, sock: ssl.SSLSocket):
        self._sock = sock
        self._to = sock.makefile("w")
        self._from = sock.makefile("r")

    def stop(self) -> None:
        for close in (self._to.close, self._from.close, self._sock.close):
            try:
                close()
            except OSError:
                pass  # the other side may have gone first


class Host:
    """Waits for machines to join. Each code lets in one machine."""

    def __init__(self, port: int = PORT, announce: bool = True):
        self.code = new_code()
        self._listener = socket.create_server(("", port), family=socket.AF_INET6, dualstack_ipv6=True)
        self.port = self._listener.getsockname()[1]
        self._zc = _announce(self.port) if announce else None

    def _accept(self, key: bytes, wait_s: float | None = None) -> ssl.SSLSocket:
        ctx = _context(ssl.PROTOCOL_TLS_SERVER)
        ctx.set_psk_server_callback(lambda _identity: key)
        end = None if wait_s is None else time.monotonic() + wait_s
        while True:
            self._listener.settimeout(None if end is None else max(0.01, end - time.monotonic()))
            raw, _ = self._listener.accept()  # socket.timeout (an OSError) once wait_s has passed
            raw.settimeout(HANDSHAKE_S)
            try:
                s = ctx.wrap_socket(raw, server_side=True)
            except OSError:  # wrong code, or not tailor at all
                raw.close()
                continue
            s.settimeout(None)
            _keep_alive(s)
            return s

    def accept(self) -> Joined:
        """A machine to measure."""
        s = self._accept(_key(self.code))
        self.code = new_code()
        s.sendall(b"D")
        return Joined(s)

    def accept_worker(self, wait_s: float = 30):
        """A machine to train on: a Duplex to it, receiving raw (for passing on)."""
        from .duplex import Duplex

        a = self._accept(_key(self.code))
        self.code = new_code()
        secret = secrets.token_bytes(32)
        a.sendall(b"W" + secret)
        try:
            b = self._accept(_second_key(secret), wait_s)
        except OSError:
            a.close()
            raise
        return Duplex(a, b, raw=True)  # this side sends on a and receives on b

    def close(self) -> None:
        if self._zc:
            self._zc.close()  # also withdraws the announcement
            self._zc = None
        self._listener.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def _announce(port: int):
    import ifaddr
    from zeroconf import ServiceInfo, Zeroconf

    ips = [ip.ip for a in ifaddr.get_adapters() for ip in a.ips if ip.is_IPv4 and not ip.ip.startswith("127.")]
    name = f"{socket.gethostname().split('.')[0]}-{secrets.token_hex(3)}"
    zc = Zeroconf()
    zc.register_service(
        ServiceInfo(SERVICE, f"{name}.{SERVICE}", port=port, parsed_addresses=ips, server=f"{name}.local.")
    )
    return zc


def find(seconds: float = 3) -> list[tuple[str, int]]:
    """Addresses that claim to be tailor hosts. Anyone on the network can claim that."""
    from zeroconf import ServiceBrowser, Zeroconf

    found: list[tuple[str, int]] = []

    class Listener:
        def add_service(self, zc, kind, name):
            info = zc.get_service_info(kind, name)
            if info:
                found.extend((a, info.port) for a in info.parsed_addresses())

        def update_service(self, *_): ...
        def remove_service(self, *_): ...

    zc = Zeroconf()
    try:
        ServiceBrowser(zc, SERVICE, Listener())
        time.sleep(seconds)
    finally:
        zc.close()
    return found


def _second_key(secret: bytes) -> bytes:
    return hashlib.sha256(b"tailor/join/second" + secret).digest()


def _connect(key: bytes, host: str, port: int) -> ssl.SSLSocket:
    ctx = _context(ssl.PROTOCOL_TLS_CLIENT)
    ctx.set_psk_client_callback(lambda _hint: ("tailor", key))
    raw = socket.create_connection((host, port), timeout=3)
    raw.settimeout(HANDSHAKE_S)
    try:
        s = ctx.wrap_socket(raw)
    except OSError:
        raw.close()
        raise
    s.settimeout(None)
    _keep_alive(s)
    return s


def connect(code: str, host: str, port: int = PORT) -> ssl.SSLSocket:
    return _connect(_key(code), host, port)


def _read(sock: ssl.SSLSocket, n: int) -> bytes:
    buf = b""
    while len(buf) < n:
        got = sock.recv(n - len(buf))
        if not got:
            raise ConnectionError("the host closed the connection")
        buf += got
    return buf


def work(sock: ssl.SSLSocket, host: str, port: int, device: str | None = None, log=print) -> None:
    """Do what the host asks until it leaves."""
    try:
        mode = _read(sock, 1)
    except OSError:
        sock.close()
        return
    if mode == b"W":
        from .duplex import Duplex
        from .worker import Worker

        try:
            second = _connect(_second_key(_read(sock, 32)), host, port)
        except OSError:
            sock.close()
            raise
        log("Training: this machine is part of the chain.")
        with sock, second:
            Worker(device).run(Duplex(second, sock))  # sends on the second, receives on the first
        return
    with sock, sock.makefile("r") as requests, sock.makefile("w") as answers:
        try:
            serve(requests, answers)
        except OSError:
            pass
