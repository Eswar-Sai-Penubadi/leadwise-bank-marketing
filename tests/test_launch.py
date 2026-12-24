from scripts import launch


def test_port_fallback(monkeypatch):
    class FakeSocket:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def bind(self, addr):
            assert addr[0] == "127.0.0.1"
            if addr[1] == launch.DEFAULT:
                raise OSError("occupied")

    monkeypatch.setattr(launch.socket, "socket", FakeSocket)
    assert launch.free_port(launch.DEFAULT) == launch.DEFAULT + 10


def test_ownership(monkeypatch):
    record = {"pid": 1234, "token": "xyz"}
    monkeypatch.setattr(
        launch.subprocess, "check_output", lambda *a, **k: "unrelated process"
    )
    assert not launch.owns(record)
    monkeypatch.setattr(
        launch.subprocess,
        "check_output",
        lambda *a, **k: f"python -m streamlit run {launch.ROOT}/app.py -- --owner=xyz",
    )
    assert launch.owns(record)
    assert not launch.owns({"pid": 1234, "token": "different"})
    assert not launch.owns({})
