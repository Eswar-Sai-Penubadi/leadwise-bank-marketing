"""Start or stop only this project's Streamlit instance on macOS."""

from pathlib import Path
import argparse, json, os, secrets, socket, subprocess, sys, time, urllib.request, signal, fcntl

ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / ".runtime"
PID = STATE / "instance.json"
DEFAULT = 8501
HOST = "127.0.0.1"


def owns(info: dict) -> bool:
    """Match PID, per-launch random token and app path to prevent PID reuse errors."""
    if type(info.get("pid")) is not int or info["pid"] < 2 or not info.get("token"):
        return False
    try:
        command = subprocess.check_output(
            ["/bin/ps", "-ww", "-p", str(info["pid"]), "-o", "command="],
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except (OSError, subprocess.CalledProcessError):
        return False
    return (
        "streamlit run" in command
        and str(ROOT / "app.py") in command
        and ("--owner=" + info["token"]) in command.split()
    )


def free_port(start: int) -> int:
    for n in [start] + list(range(start + 10, start + 100)):
        try:
            with socket.socket() as sock:
                sock.bind((HOST, n))
        except OSError:
            continue
        return n
    raise RuntimeError(
        "No available localhost port. Try again after closing another service."
    )


def healthy(url):
    try:
        with urllib.request.urlopen(url + "/_stcore/health", timeout=1) as response:
            return response.read().strip() == b"ok"
    except OSError:
        return False


def launch(stop=False, show=True):
    STATE.mkdir(exist_ok=True)
    with (STATE / "launch.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            info = json.loads(PID.read_text())
        except (OSError, ValueError):
            info = {}
        live = owns(info)
        if stop:
            if live:
                os.kill(info["pid"], signal.SIGTERM)
                for _ in range(60):
                    if not owns(info):
                        break
                    time.sleep(0.15)
                if owns(info):
                    raise RuntimeError(
                        "Still shutting down. Retry ./run.command --stop in a few seconds."
                    )
                print("Stopped", info["url"])
            else:
                print("No managed process for", ROOT.name)
            PID.unlink(missing_ok=True)
            return
        if not live:
            port = free_port(DEFAULT)
            if port != DEFAULT:
                print(f"{DEFAULT} occupied. Using {port}.")
            token = secrets.token_hex(16)
            url = f"http://{HOST}:{port}"
            cmd = [
                str(ROOT / ".venv/bin/python"),
                "-m",
                "streamlit",
                "run",
                str(ROOT / "app.py"),
                "--server.address",
                HOST,
                "--server.port",
                str(port),
                "--server.headless",
                "true",
                "--server.fileWatcherType",
                "none",
                "--browser.gatherUsageStats",
                "false",
                "--",
                "--owner=" + token,
            ]
            with (STATE / "server.log").open("w") as log:
                server = subprocess.Popen(
                    cmd,
                    cwd=ROOT,
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=log,
                    start_new_session=True,
                )
            info = dict(pid=server.pid, url=url, token=token)
            PID.write_text(json.dumps(info))
            for _ in range(150):
                if server.poll() is not None:
                    PID.unlink(missing_ok=True)
                    raise RuntimeError(
                        "Server exited. See .runtime/server.log and run setup.command."
                    )
                if healthy(url):
                    break
                time.sleep(0.2)
        if not healthy(info["url"]) or not owns(info):
            raise RuntimeError(
                "Could not verify this app. Inspect .runtime/server.log."
            )
        (STATE / "verified.json").write_text(
            json.dumps(
                {
                    "url": info["url"],
                    "health": "ok",
                    "pid": info["pid"],
                    "at": time.strftime("%Y-%m-%d %H:%M:%S"),
                }
            )
        )
        print("Ready", info["url"])
        if show and sys.platform == "darwin":
            subprocess.run(["/usr/bin/open", info["url"]], check=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stop", action="store_true")
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    try:
        launch(args.stop, not args.no_browser)
    except Exception as e:
        print("Launch control:", e, file=sys.stderr)
        sys.exit(1)
