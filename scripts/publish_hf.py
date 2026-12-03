"""Publish `kirtis-benchmarks` dataset and `kirtis` Gradio Space to Hugging Face Hub."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from benchmarks.export_hf_dataset import DEFAULT_OUT_DIR, export_hf_dataset  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Publish kirtis dataset & Space to Hugging Face Hub.")
    ap.add_argument("--namespace", type=str, default="", help="HF username/org (defaults to whoami)")
    ap.add_argument("--skip-dataset", action="store_true")
    ap.add_argument("--skip-space", action="store_true")
    args = ap.parse_args(argv)

    try:
        from huggingface_hub import HfApi
    except ImportError as exc:  # pragma: no cover
        raise ImportError("Requires `huggingface-hub`. Install with: pip install huggingface-hub") from exc

    api = HfApi()
    info = api.whoami()
    token_role = (info.get("auth") or {}).get("accessToken", {}).get("role")
    namespace = args.namespace or str(info.get("name") or "")
    if not namespace:
        raise RuntimeError("Could not determine Hugging Face namespace from whoami().")

    if token_role == "read":
        print(
            "ERROR: Active Hugging Face token is read-only (`role: read`).\n"
            "Create a Write token at https://huggingface.co/settings/tokens and run:\n"
            "  hf auth login   # or: huggingface-cli login\n"
            "Then re-run: python scripts/publish_hf.py",
            file=sys.stderr,
        )
        return 1

    result: dict[str, object] = {"namespace": namespace}

    if not args.skip_dataset:
        counts = export_hf_dataset(out_dir=DEFAULT_OUT_DIR)
        ds_id = f"{namespace}/kirtis-benchmarks"
        api.create_repo(repo_id=ds_id, repo_type="dataset", exist_ok=True)
        api.upload_folder(
            folder_path=str(DEFAULT_OUT_DIR),
            repo_id=ds_id,
            repo_type="dataset",
            commit_message="Upload kirtis Lithuanian accentuation benchmark suites (v0.1.0)",
        )
        result["dataset"] = {
            "url": f"https://huggingface.co/datasets/{ds_id}",
            "counts": counts,
            "files": api.list_repo_files(repo_id=ds_id, repo_type="dataset"),
        }

    if not args.skip_space:
        sp_dir = ROOT / "space"
        sp_id = f"{namespace}/kirtis"
        api.create_repo(repo_id=sp_id, repo_type="space", space_sdk="gradio", exist_ok=True)
        api.upload_folder(
            folder_path=str(sp_dir),
            repo_id=sp_id,
            repo_type="space",
            commit_message="Deploy kirtis Gradio demo Space (v0.1.0)",
        )
        runtime = api.get_space_runtime(repo_id=sp_id)
        result["space"] = {
            "url": f"https://huggingface.co/spaces/{sp_id}",
            "stage": getattr(runtime, "stage", None),
            "files": api.list_repo_files(repo_id=sp_id, repo_type="space"),
        }

    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
