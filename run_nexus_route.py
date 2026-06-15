#!/usr/bin/env python3
"""Bootstrap, validate, and run the NexusRoute customer-care workflow."""

from __future__ import annotations

import getpass
import os
import shutil
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path


BANNER = r"""
 _   _ _______  ___   _ _   _ ____      ____   ___  _   _ _____ _____
| \ | | ____\ \/ / | | | | | / ___|    |  _ \ / _ \| | | |_   _| ____|
|  \| |  _|  \  /| | | | | | \___ \    | |_) | | | | | | | | | |  _|
| |\  | |___ /  \| |_| | |_| |___) |   |  _ <| |_| | |_| | | | | |___
|_| \_|_____/_/\_\\___/ \___/|____/    |_| \_\\___/ \___/  |_| |_____|

                         Nexus_route
"""

MINIMUM_PYTHON = (3, 10)
REQUIRED_PROJECT_FILES = (
    Path("requirements.txt"),
    Path("workflow/workflow.py"),
    Path("workflow/nodes.py"),
    Path("data/vector_data/amazon_customer_service_augmented/index.faiss"),
    Path("data/vector_data/amazon_customer_service_augmented/index.pkl"),
    Path("data/vector_data/facebook_customer_service_augmented/index.faiss"),
    Path("data/vector_data/facebook_customer_service_augmented/index.pkl"),
)

IMPORT_CHECK = """
import faiss
import groq
import gtts
import langchain
import langchain_community
import langchain_groq
import langchain_huggingface
import langgraph
import pygame
import rank_bm25
import requests
import sentence_transformers
import sounddevice
import whisper
print("All runtime packages imported successfully.")
"""

GROQ_CHECK = """
import os
from groq import Groq
models = Groq(api_key=os.environ["GROQ_API_KEY"]).models.list()
if not models.data:
    raise RuntimeError("Groq returned an empty model list")
print(f"Groq API key accepted ({len(models.data)} models available).")
"""

MODEL_AND_WORKFLOW_CHECK = """
import sys
from pathlib import Path

root = Path.cwd()
sys.path.insert(0, str(root / "workflow"))

import whisper
print("Loading the Whisper tiny model...")
whisper.load_model("tiny")

from nodes import load_retriever
for company in ("amazon", "facebook"):
    print(f"Loading the {company.title()} hybrid index...")
    documents = load_retriever(company).invoke("customer service")
    if not documents:
        raise RuntimeError(f"The {company} index returned no documents")

from workflow import CustomerCareWorkflow
CustomerCareWorkflow()
print("Models, vector indexes, and LangGraph workflow loaded successfully.")
"""

AUDIO_CHECK = """
import sounddevice as sd
devices = sd.query_devices()
inputs = [device for device in devices if device["max_input_channels"] > 0]
outputs = [device for device in devices if device["max_output_channels"] > 0]
if not inputs:
    raise RuntimeError("No microphone/input device detected")
if not outputs:
    raise RuntimeError("No speaker/output device detected")
print(f"Audio devices available ({len(inputs)} input, {len(outputs)} output).")
"""


class StartupError(RuntimeError):
    """Raised when a required launcher step cannot be completed."""


def get_groq_api_key(
    environment: Mapping[str, str] = os.environ,
    prompt: Callable[[str], str] = getpass.getpass,
) -> str:
    """Read a Groq key without echoing it or mutating the environment."""
    existing_key = environment.get("GROQ_API_KEY", "").strip()
    message = "Groq API key"
    if existing_key:
        message += " (press Enter to reuse GROQ_API_KEY)"

    entered_key = prompt(f"{message}: ").strip()
    key = entered_key or existing_key
    if not key:
        raise ValueError("Groq API key is required")
    return key


def missing_project_files(
    project_root: Path,
    required_files: Sequence[Path],
) -> list[Path]:
    """Return missing project paths without leaking absolute machine paths."""
    return [path for path in required_files if not (project_root / path).is_file()]


def virtualenv_python(project_root: Path, platform_name: str = os.name) -> Path:
    """Return the Python executable used by the project-local virtualenv."""
    if platform_name == "nt":
        return project_root / ".venv" / "Scripts" / "python.exe"
    return project_root / ".venv" / "bin" / "python"


def child_environment(api_key: str, parent: Mapping[str, str] = os.environ) -> dict[str, str]:
    """Build an isolated child environment containing the session-only API key."""
    environment = dict(parent)
    environment["GROQ_API_KEY"] = api_key
    environment["PYTHONUNBUFFERED"] = "1"
    environment["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"
    return environment


def run_required_step(
    label: str,
    command: Sequence[str | Path],
    project_root: Path,
    environment: Mapping[str, str] | None = None,
) -> None:
    """Run a required command and turn process failures into a clear startup error."""
    print(f"\n[....] {label}", flush=True)
    try:
        subprocess.run(
            [str(part) for part in command],
            cwd=project_root,
            env=dict(environment) if environment is not None else None,
            check=True,
        )
    except FileNotFoundError as error:
        raise StartupError(f"{label}: command not found: {command[0]}") from error
    except subprocess.CalledProcessError as error:
        raise StartupError(f"{label} failed with exit code {error.returncode}") from error
    print(f"[ OK ] {label}", flush=True)


def ensure_virtualenv(project_root: Path) -> Path:
    """Create the project virtualenv and make sure it contains pip."""
    python = virtualenv_python(project_root)
    if not python.is_file():
        run_required_step(
            "Creating .venv",
            (sys.executable, "-m", "venv", project_root / ".venv"),
            project_root,
        )

    pip_check = subprocess.run(
        (str(python), "-m", "pip", "--version"),
        cwd=project_root,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    if pip_check.returncode != 0:
        run_required_step(
            "Bootstrapping pip in .venv",
            (python, "-m", "ensurepip", "--upgrade"),
            project_root,
        )
    return python


def install_dependencies(project_root: Path, python: Path) -> None:
    """Install the complete runtime dependency set into the project virtualenv."""
    run_required_step(
        "Installing and verifying dependencies",
        (
            python,
            "-m",
            "pip",
            "install",
            "--disable-pip-version-check",
            "--quiet",
            "-r",
            project_root / "requirements.txt",
        ),
        project_root,
    )


def run_preflight_checks(
    project_root: Path,
    python: Path,
    environment: Mapping[str, str],
) -> None:
    """Run every fatal and advisory check needed before workflow startup."""
    missing = missing_project_files(project_root, REQUIRED_PROJECT_FILES)
    if missing:
        formatted = "\n  - ".join(str(path) for path in missing)
        raise StartupError(f"Required project files are missing:\n  - {formatted}")
    print("[ OK ] Required workflow and vector-index files found.")

    if shutil.which("ffmpeg") is None:
        raise StartupError("FFmpeg is required by Whisper but was not found on PATH")
    print("[ OK ] FFmpeg is available.")

    run_required_step(
        "Compiling Python sources",
        (
            python,
            "-m",
            "py_compile",
            project_root / "workflow/workflow.py",
            project_root / "workflow/nodes.py",
            project_root / "agents/agent.py",
        ),
        project_root,
        environment,
    )
    run_required_step(
        "Importing runtime packages",
        (python, "-c", IMPORT_CHECK),
        project_root,
        environment,
    )
    run_required_step(
        "Validating Groq API access",
        (python, "-c", GROQ_CHECK),
        project_root,
        environment,
    )
    run_required_step(
        "Loading AI models, indexes, and workflow graph",
        (python, "-c", MODEL_AND_WORKFLOW_CHECK),
        project_root,
        environment,
    )

    print("\n[....] Checking audio devices", flush=True)
    audio_result = subprocess.run(
        (str(python), "-c", AUDIO_CHECK),
        cwd=project_root,
        env=dict(environment),
        check=False,
    )
    if audio_result.returncode == 0:
        print("[ OK ] Checking audio devices")
    else:
        print("[WARN] Audio-device check failed; typed input/text output may still work.")


def main() -> int:
    """Run the complete bootstrap and then start the real workflow process."""
    print(BANNER, flush=True)
    project_root = Path(__file__).resolve().parent

    try:
        if sys.version_info < MINIMUM_PYTHON:
            required = ".".join(str(part) for part in MINIMUM_PYTHON)
            raise StartupError(f"Python {required} or newer is required")

        api_key = get_groq_api_key()

        bootstrap_missing = missing_project_files(project_root, (Path("requirements.txt"),))
        if bootstrap_missing:
            raise StartupError("requirements.txt is missing")

        python = ensure_virtualenv(project_root)
        install_dependencies(project_root, python)
        environment = child_environment(api_key)
        run_preflight_checks(project_root, python, environment)

        print("\n" + "=" * 68)
        print("All checks passed. Starting Nexus_route...")
        print("=" * 68 + "\n", flush=True)
        completed = subprocess.run(
            (str(python), str(project_root / "workflow/workflow.py")),
            cwd=project_root,
            env=environment,
            check=False,
        )
        return completed.returncode
    except (StartupError, ValueError) as error:
        print(f"\n[FAIL] {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nStartup cancelled.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
