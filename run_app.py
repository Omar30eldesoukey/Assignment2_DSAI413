from __future__ import annotations

import hashlib
import os
import subprocess
import sys
import venv
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
VENV_DIR = PROJECT_DIR / ".venv"
REQUIREMENTS_FILE = PROJECT_DIR / "requirements.txt"
APP_FILE = PROJECT_DIR / "app.py"
MARKER_FILE = VENV_DIR / ".requirements.sha256"


def hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def ensure_venv() -> Path:
    python_executable = VENV_DIR / "Scripts" / "python.exe"
    if python_executable.exists():
        return python_executable

    builder = venv.EnvBuilder(with_pip=True, clear=False, symlinks=False, upgrade_deps=False)
    builder.create(VENV_DIR)
    return python_executable


def run(command: list[str]) -> None:
    subprocess.check_call(command, cwd=PROJECT_DIR)


def install_requirements(python_executable: Path) -> None:
    if not REQUIREMENTS_FILE.exists():
        raise FileNotFoundError(f"Missing requirements file: {REQUIREMENTS_FILE}")

    current_hash = hash_file(REQUIREMENTS_FILE)
    cached_hash = MARKER_FILE.read_text(encoding="utf-8").strip() if MARKER_FILE.exists() else ""
    if cached_hash == current_hash:
        return

    run([str(python_executable), "-m", "pip", "install", "--upgrade", "pip"])
    run([str(python_executable), "-m", "pip", "install", "-r", str(REQUIREMENTS_FILE)])
    MARKER_FILE.write_text(current_hash, encoding="utf-8")


def main() -> None:
    if not APP_FILE.exists():
        raise FileNotFoundError(f"Missing app file: {APP_FILE}")

    python_executable = ensure_venv()
    install_requirements(python_executable)

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"

    subprocess.run(
        [str(python_executable), "-m", "streamlit", "run", str(APP_FILE)],
        cwd=PROJECT_DIR,
        env=env,
        check=True,
    )


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as exc:
        print(f"Failed to start Streamlit: {exc}", file=sys.stderr)
        raise SystemExit(exc.returncode) from exc
