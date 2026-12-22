import socket
import ssl
import subprocess
import threading

import pytest

from tailor import join
from tailor.machine import MachineError


@pytest.fixture
def host():
    with join.Host(port=0, announce=False) as h:
        h.joined = []
        t = threading.Thread(target=lambda: h.joined.append(h.accept()), daemon=True)
        t.start()
        h.wait = lambda: (t.join(5), h.joined[0])[1]
        yield h


def lend(code, port):
    sock = join.connect(code, "127.0.0.1", port)
    t = threading.Thread(target=join.work, args=(sock, "127.0.0.1", port), daemon=True)
    t.start()
    return sock, t


def test_join_work_and_leave(host):
    _, worker = lend(host.code.upper().replace("-", " "), host.port)
    with host.wait() as m:
        assert m.call("echo", reply=3) == "xxx"
        assert m.link(size=100_000)["send_bps"] > 0
        with pytest.raises(MachineError, match="KeyError"):
            m.call("shell", command="ls")
    worker.join(5)
    assert not worker.is_alive()


def test_strangers_are_refused_and_the_host_keeps_waiting(host):
    with pytest.raises(ssl.SSLError):
        join.connect(join.new_code(), "127.0.0.1", host.port)
    with socket.create_connection(("127.0.0.1", host.port)) as s:
        s.sendall(b'{"op": "echo"}\n' * 20)
    assert not host.joined
    lend(host.code, host.port)
    host.wait().stop()


def test_a_code_works_once(host):
    code = host.code
    lend(code, host.port)
    host.wait().stop()
    assert host.code != code
    threading.Thread(target=lambda: pytest.raises(OSError, host.accept), daemon=True).start()
    with pytest.raises(ssl.SSLError):
        join.connect(code, "127.0.0.1", host.port)


@pytest.mark.parametrize("version", [ssl.TLSVersion.TLSv1_2, ssl.TLSVersion.TLSv1_3])
def test_a_fake_host_with_a_certificate_is_refused(tmp_path, version):
    cert, key = tmp_path / "c.pem", tmp_path / "k.pem"
    subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-subj", "/CN=tailor",
                    "-keyout", key, "-out", cert], check=True, capture_output=True)
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.minimum_version = ctx.maximum_version = version
    ctx.load_cert_chain(cert, key)
    with socket.create_server(("127.0.0.1", 0)) as listener:
        def fake():
            raw, _ = listener.accept()
            with raw, pytest.raises(OSError):
                ctx.wrap_socket(raw, server_side=True)
        t = threading.Thread(target=fake, daemon=True)
        t.start()
        with pytest.raises(OSError):
            join.connect(join.new_code(), "127.0.0.1", listener.getsockname()[1])
        t.join(5)


def test_losing_the_other_machine_is_reported(host):
    sock, _ = lend(host.code, host.port)
    m = host.wait()
    sock.shutdown(socket.SHUT_RDWR)
    with pytest.raises(MachineError, match="gone"):
        m.call("echo")
    m.stop()
