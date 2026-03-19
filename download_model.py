from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import snapshot_download


REPO_ROOT = Path(__file__).resolve().parent
MODELS_DIR = REPO_ROOT / "models"
MODEL_SNAPSHOTS = {
    "gliner_pii": "urchade/gliner_multi_pii-v1",
    "prompt_injection_model": "ProtectAI/deberta-v3-base-prompt-injection-v2",
    "deberta_zeroshot": "MoritzLaurer/deberta-v3-base-zeroshot-v1",
}


def download_model(local_folder: str, repo_id: str) -> None:
    target_dir = MODELS_DIR / local_folder
    target_dir.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {repo_id} -> {target_dir}")
    snapshot_download(
        repo_id=repo_id,
        local_dir=str(target_dir),
        local_dir_use_symlinks=False,
    )
    print(f"Finished: {repo_id}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Download required local Hugging Face models.")
    parser.add_argument(
        "--model",
        choices=["all", *MODEL_SNAPSHOTS.keys()],
        default="all",
        help="Download one model folder or all required model folders.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    selected = MODEL_SNAPSHOTS.items()
    if args.model != "all":
        selected = [(args.model, MODEL_SNAPSHOTS[args.model])]

    for local_folder, repo_id in selected:
        download_model(local_folder, repo_id)

    print("All requested model downloads completed.")


if __name__ == "__main__":
    main()
