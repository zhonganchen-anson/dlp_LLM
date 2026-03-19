from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

from huggingface_hub import snapshot_download


REPO_ROOT = Path(__file__).resolve().parent
MODELS_DIR = REPO_ROOT / "models"
REPO_MARKER_FILENAME = ".hf_repo_id"
LEGACY_MODEL_REPO_IDS = {
    "gliner_pii": (
        "urchade/gliner_multi_pii-v1",
    ),
}
MODEL_SNAPSHOTS = {
    "gliner_pii": "nvidia/gliner-pii",
    "prompt_injection_model": "ProtectAI/deberta-v3-base-prompt-injection-v2",
    "deberta_zeroshot": "MoritzLaurer/deberta-v3-base-zeroshot-v1",
}


def detect_existing_repo_id(target_dir: Path) -> str | None:
    marker_path = target_dir / REPO_MARKER_FILENAME
    if marker_path.exists():
        value = marker_path.read_text(encoding="utf-8", errors="ignore").strip()
        if value:
            return value

    readme_path = target_dir / "README.md"
    if not readme_path.exists():
        return None

    readme_text = readme_path.read_text(encoding="utf-8", errors="ignore").lower()
    known_repo_ids: dict[str, str] = {repo_id.lower(): repo_id for repo_id in MODEL_SNAPSHOTS.values()}
    for repo_ids in LEGACY_MODEL_REPO_IDS.values():
        for repo_id in repo_ids:
            known_repo_ids[repo_id.lower()] = repo_id
    for lowered_repo_id, repo_id in known_repo_ids.items():
        if lowered_repo_id in readme_text:
            return repo_id
    return None


def disable_offline_download_env() -> None:
    for env_name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        os.environ[env_name] = "0"
    try:
        import huggingface_hub.constants as hf_constants

        hf_constants.HF_HUB_OFFLINE = False
    except Exception:
        pass


def download_model(local_folder: str, repo_id: str, *, fresh: bool = False) -> None:
    target_dir = MODELS_DIR / local_folder
    if target_dir.exists():
        existing_repo_id = detect_existing_repo_id(target_dir)
        if fresh:
            print(f"Removing existing folder before download: {target_dir}")
            shutil.rmtree(target_dir)
        elif existing_repo_id and existing_repo_id != repo_id:
            raise RuntimeError(
                f"{target_dir} currently looks like {existing_repo_id}. "
                f"Re-run with --fresh to replace it with {repo_id}."
            )

    target_dir.parent.mkdir(parents=True, exist_ok=True)
    disable_offline_download_env()
    print(f"Downloading {repo_id} -> {target_dir}")
    snapshot_download(
        repo_id=repo_id,
        local_dir=str(target_dir),
        local_dir_use_symlinks=False,
    )
    (target_dir / REPO_MARKER_FILENAME).write_text(f"{repo_id}\n", encoding="utf-8")
    print(f"Finished: {repo_id}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Download required local Hugging Face models.")
    parser.add_argument(
        "--model",
        choices=["all", *MODEL_SNAPSHOTS.keys()],
        default="all",
        help="Download one model folder or all required model folders.",
    )
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Delete the existing target folder before downloading. Use this when replacing one model repo with another.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    selected = MODEL_SNAPSHOTS.items()
    if args.model != "all":
        selected = [(args.model, MODEL_SNAPSHOTS[args.model])]

    for local_folder, repo_id in selected:
        download_model(local_folder, repo_id, fresh=args.fresh)

    print("All requested model downloads completed.")


if __name__ == "__main__":
    main()
