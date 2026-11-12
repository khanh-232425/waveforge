import subprocess
import sys
from pathlib import Path


def main() -> None:
    raise SystemExit(
        subprocess.call(
            [
                sys.executable,
                "-m",
                "streamlit",
                "run",
                str(Path(__file__).with_name("app.py")),
                "--server.address",
                "127.0.0.1",
                "--browser.gatherUsageStats",
                "false",
                *sys.argv[1:],
            ]
        )
    )
