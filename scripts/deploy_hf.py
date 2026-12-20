#!/usr/bin/env python3
"""Stage and upload the Streamlit app to a Hugging Face Space from your local machine.

Usage:
    python scripts/deploy_hf.py --dry-run
    python scripts/deploy_hf.py --space <user>/<space-name>

The HF token is read from (in order): --token, the HF_TOKEN environment
variable, or a HF_TOKEN entry in the project's .env file.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_SPACE_ID = "Viddwny/toxic-comment-classifier"
DEFAULT_STAGE_DIR = ROOT_DIR / "hf_space"

STAGE_FILES = [
    "app.py",
    "requirements.txt",
    "src/__init__.py",
    "src/preprocessing.py",
    "model/pipeline_final.joblib",
    "model/metrics.json",
    "data/new_kamusalay.csv",
]

DELETE_PATTERNS = ["*.py", "src/**", "model/**", "data/**"]

FRONTMATTER = (
    "---\n"
    "title: Indonesian Toxic Comment Classifier\n"
    "emoji: \U0001f6e1\ufe0f\n"
    "colorFrom: red\n"
    "colorTo: indigo\n"
    "sdk: streamlit\n"
    "app_file: app.py\n"
    "pinned: false\n"
    "---\n"
    "\n"
)


def read_dotenv(path: Path) -> dict[str, str]:
    """Parse simple KEY=VALUE lines from a .env file without extra dependencies."""
    values: dict[str, str] = {}
    if not path.exists():
        return values
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            values[key] = value
    return values


def git_short_sha() -> str:
    """Return the short HEAD commit hash, or an empty string if unavailable."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=ROOT_DIR,
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return ""
    return result.stdout.strip()


def stage_space(stage_dir: Path) -> list[str]:
    """Copy the Space files into stage_dir and write README.md with YAML frontmatter."""
    missing = [rel for rel in STAGE_FILES if not (ROOT_DIR / rel).is_file()]
    if missing:
        raise FileNotFoundError("Missing required file(s): " + ", ".join(missing))

    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True)

    for rel in STAGE_FILES:
        dst = stage_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT_DIR / rel, dst)

    readme_body = (ROOT_DIR / "README.md").read_text(encoding="utf-8")
    (stage_dir / "README.md").write_text(FRONTMATTER + readme_body, encoding="utf-8")

    return [*STAGE_FILES, "README.md"]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Stage the app and upload it to a Hugging Face Space.",
    )
    parser.add_argument(
        "--space",
        help=(
            "Target Space id (<user>/<space-name>). "
            "Defaults to HF_SPACE_ID or " + DEFAULT_SPACE_ID + "."
        ),
    )
    parser.add_argument(
        "--token",
        help="Hugging Face access token (write). Defaults to HF_TOKEN or .env.",
    )
    parser.add_argument(
        "--stage-dir",
        type=Path,
        default=DEFAULT_STAGE_DIR,
        help="Directory used to stage files before upload (default: hf_space/).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only stage the files locally; do not upload.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    dotenv = read_dotenv(ROOT_DIR / ".env")

    space_id = (
        args.space
        or os.environ.get("HF_SPACE_ID")
        or dotenv.get("HF_SPACE_ID")
        or DEFAULT_SPACE_ID
    ).strip()
    token = (
        args.token or os.environ.get("HF_TOKEN") or dotenv.get("HF_TOKEN") or ""
    ).strip()

    stage_dir = args.stage_dir.resolve()
    try:
        staged = stage_space(stage_dir)
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(f"Staged {len(staged)} files into {stage_dir}:")
    for rel in staged:
        print(f"  - {rel}")

    if args.dry_run:
        print("Dry run: nothing was uploaded.")
        return 0

    if not token:
        print(
            "Error: Hugging Face token not found.\n"
            "Set HF_TOKEN in your environment or .env file, create a Write token at "
            "https://huggingface.co/settings/tokens, or pass --token.",
            file=sys.stderr,
        )
        return 1

    try:
        from huggingface_hub import HfApi
    except ImportError:
        print(
            "Error: huggingface_hub is not installed.\n"
            "Run: pip install -r requirements-dev.txt",
            file=sys.stderr,
        )
        return 1

    sha = git_short_sha()
    commit_message = f"Manual deploy from local ({sha})" if sha else "Manual deploy from local"

    print(f"Uploading to Space {space_id} ...")
    try:
        api = HfApi(token=token)
        api.upload_folder(
            folder_path=str(stage_dir),
            repo_id=space_id,
            repo_type="space",
            commit_message=commit_message,
            delete_patterns=DELETE_PATTERNS,
        )
    except Exception as exc:  # noqa: BLE001 - surface any hub/network error cleanly
        print(f"Error: upload failed: {exc}", file=sys.stderr)
        return 1

    print(f"Done. Space: https://huggingface.co/spaces/{space_id}")
    print("The Space will rebuild automatically; this usually takes about a minute.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
