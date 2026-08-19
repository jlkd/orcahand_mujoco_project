"""Keep MuJoCo's native GUI lifetime isolated from the calling terminal."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any


class ViewerClosed(RuntimeError):
    """Raised when a user closes a passive viewer during a rollout."""


def viewer_is_closed(env: Any) -> bool:
    """Return true after a passive viewer has been created and then closed."""

    base_env = env.unwrapped
    viewer = getattr(base_env, "_viewer", None)
    return viewer is not None and not viewer.is_running()


def write_result(path: Path | None, result: dict[str, Any]) -> None:
    """Atomically publish a child result before native viewer teardown."""

    if path is None:
        print(json.dumps(result, indent=2), flush=True)
        return
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(result), encoding="utf-8")
    temporary.replace(path)


def run_isolated_viewer() -> dict[str, Any]:
    """Run this script as a child and forcibly reap problematic GLX teardown."""

    with tempfile.TemporaryDirectory(prefix="orca_mujoco_viewer_") as directory:
        result_path = Path(directory) / "result.json"
        command = [
            sys.executable,
            *sys.argv,
            "--_viewer-child",
            "--_result-file",
            str(result_path),
        ]
        process = subprocess.Popen(command)
        try:
            while not result_path.exists():
                return_code = process.poll()
                if return_code is not None:
                    raise RuntimeError(
                        f"MuJoCo viewer child exited with status {return_code} "
                        "before publishing a result"
                    )
                time.sleep(0.05)
            result = json.loads(result_path.read_text(encoding="utf-8"))
        except KeyboardInterrupt:
            process.terminate()
            try:
                process.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                process.kill()
            raise

        # Affected GLX drivers can hang after the viewer window is destroyed.
        # The result is already safely published, so never let native teardown
        # retain control of the user's terminal.
        try:
            process.wait(timeout=0.5)
        except subprocess.TimeoutExpired:
            process.terminate()
            try:
                process.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=2.0)
        return result
