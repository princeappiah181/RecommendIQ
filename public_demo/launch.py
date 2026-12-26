"""Run both processes in one Render web service with private API on loopback."""

import os
import signal
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import urlopen

API_PORT = 8000


def main():
    port = int(os.environ.get("PORT", "10000"))
    if not 1 <= port <= 65535 or port == API_PORT:
        raise ValueError("Invalid public service port.")
    processes = []

    def shutdown(_signum, _frame):
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, shutdown)
    signal.signal(signal.SIGINT, shutdown)
    try:
        backend = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "public_demo.api:app_factory",
                "--factory",
                "--host",
                "127.0.0.1",
                "--port",
                str(API_PORT),
                "--workers",
                "1",
                "--no-access-log",
            ]
        )
        processes.append(backend)
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            if backend.poll() is not None:
                raise RuntimeError("Private demo API exited during startup.")
            try:
                with urlopen(
                    f"http://127.0.0.1:{API_PORT}/health/ready", timeout=1
                ) as response:
                    if response.status == 200:
                        break
            except (URLError, TimeoutError):
                time.sleep(0.2)
        else:
            raise RuntimeError("Private demo API failed readiness.")
        frontend = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "streamlit",
                "run",
                "public_demo/app.py",
                "--server.address",
                "0.0.0.0",
                "--server.port",
                str(port),
                "--server.headless",
                "true",
                "--browser.gatherUsageStats",
                "false",
                "--server.fileWatcherType",
                "none",
            ]
        )
        processes.append(frontend)
        while all(process.poll() is None for process in processes):
            time.sleep(0.2)
        raise RuntimeError(
            "A demo service exited; restarting the container is required."
        )
    finally:
        for process in processes:
            if process.poll() is None:
                process.terminate()
        for process in processes:
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


if __name__ == "__main__":
    main()
