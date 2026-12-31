"""Downloading the small models: breaks, broken files and servers that cannot go on in the middle."""

import hashlib
import io
import sys
import tarfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from gameplay_search import db, setup


@pytest.fixture
def server():
    """Serves `body` and hangs up after `cut` bytes, as a bad connection does."""

    class Answer(BaseHTTPRequestHandler):
        body, cut, ranges, asked = b"", None, True, []

        def do_GET(self):
            if self.path == "/gone":
                Answer.asked.append("gone")
                self.send_error(404)
                return
            start = 0
            if Answer.ranges and "Range" in self.headers:
                start = int(self.headers["Range"].removeprefix("bytes=").rstrip("-"))
            Answer.asked.append(start)
            if start >= len(Answer.body):
                self.send_error(416)
                return
            rest = Answer.body[start:]
            self.send_response(206 if start else 200)
            self.send_header("Content-Length", str(len(rest)))
            self.end_headers()
            self.wfile.write(rest[: Answer.cut])

        def log_message(self, *_):
            pass

    Answer.asked = []
    web = ThreadingHTTPServer(("127.0.0.1", 0), Answer)
    threading.Thread(target=web.serve_forever, daemon=True).start()
    Answer.address = f"http://127.0.0.1:{web.server_port}/file"
    yield Answer
    web.shutdown()
    web.server_close()


@pytest.fixture(autouse=True)
def no_waiting(monkeypatch):
    monkeypatch.setattr(setup.time, "sleep", lambda _: None)


def archive(**files: bytes) -> bytes:
    out = io.BytesIO()
    with tarfile.open(fileobj=out, mode="w:bz2") as tar:
        for name, content in files.items():
            about = tarfile.TarInfo(f"model/{name}")
            about.size = len(content)
            tar.addfile(about, io.BytesIO(content))
    return out.getvalue()


def sha(body: bytes) -> str:
    return hashlib.sha256(body).hexdigest()


def test_a_broken_connection_goes_on_where_it_stopped(server, tmp_path):
    server.body = bytes(range(256)) * 4000
    server.cut = 300_000
    setup._download(server.address, sha(server.body), (), tmp_path / "models" / "a.onnx")
    assert (tmp_path / "models" / "a.onnx").read_bytes() == server.body
    assert server.asked[0] == 0 and len(server.asked) > 3
    assert server.asked == sorted(set(server.asked))  # every try starts later than the one before


def test_closing_the_program_keeps_what_has_arrived(server, tmp_path):
    server.body = bytes(range(256)) * 1000
    (tmp_path / "a.onnx.part").write_bytes(server.body[:100_000])
    setup._download(server.address, sha(server.body), (), tmp_path / "a.onnx")
    assert (tmp_path / "a.onnx").read_bytes() == server.body
    assert server.asked == [100_000]


def test_a_finished_part_is_not_fetched_again(server, tmp_path):
    server.body = b"all of it"
    (tmp_path / "a.onnx.part").write_bytes(server.body)
    setup._download(server.address, sha(server.body), (), tmp_path / "a.onnx")
    assert (tmp_path / "a.onnx").read_bytes() == server.body


def test_a_server_that_always_starts_at_the_beginning(server, tmp_path):
    server.body, server.ranges = b"0123456789" * 1000, False
    (tmp_path / "a.onnx.part").write_bytes(b"0123")
    setup._download(server.address, sha(server.body), (), tmp_path / "a.onnx")
    assert (tmp_path / "a.onnx").read_bytes() == server.body


def test_only_the_wanted_files_are_kept(server, tmp_path):
    server.body = archive(**{"model.onnx": b"weights", "tokens.txt": b"words", "readme": b"no"})
    setup._download(server.address, sha(server.body), ("model.onnx", "tokens.txt"), tmp_path / "speech")
    assert {p.name: p.read_bytes() for p in (tmp_path / "speech").iterdir()} == {
        "model.onnx": b"weights",
        "tokens.txt": b"words",
    }
    assert [p.name for p in tmp_path.iterdir()] == ["speech"]


def test_a_wrong_file_is_thrown_away(server, tmp_path):
    server.body = b"something else"
    with pytest.raises(setup.SetupError, match="not the file we expect"):
        setup._download(server.address, sha(b"the model"), (), tmp_path / "a.onnx")
    assert not list(tmp_path.iterdir())


def test_a_missing_file_is_asked_for_only_once(server, tmp_path):
    with pytest.raises(setup.SetupError, match="404"):
        setup._download(server.address.replace("/file", "/gone"), "", (), tmp_path / "a.onnx")
    assert server.asked == ["gone"]


def test_no_connection(tmp_path):
    with pytest.raises(setup.SetupError, match="internet connection"):
        setup._download("http://127.0.0.1:9/file", "", (), tmp_path / "a.onnx")


def test_a_sandbox_without_a_private_folder_for_the_database_lock(monkeypatch, settings, tmp_path):
    import platformdirs

    def refuse(*_):
        raise PermissionError("set XDG_RUNTIME_DIR instead")

    settings(GSEARCH_HOME=str(tmp_path))
    monkeypatch.setattr(platformdirs, "user_runtime_path", refuse)
    for name in [name for name in sys.modules if name.split(".")[0] == "pgembed"]:
        monkeypatch.delitem(sys.modules, name)  # so that it is loaded again
    db._pgembed()
    lock = sys.modules["pgembed.postgres_server"].PostgresServer.lock_path
    assert lock.parent == tmp_path / "run" and lock.parent.stat().st_mode & 0o777 == 0o700
    assert platformdirs.user_runtime_path is refuse
    for name in [name for name in sys.modules if name.split(".")[0] == "pgembed"]:
        monkeypatch.delitem(sys.modules, name)
