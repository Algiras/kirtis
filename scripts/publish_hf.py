"""Publish the `kirtis-benchmarks` dataset, the `kirtis` Space and model repos to Hugging Face Hub."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from benchmarks.export_hf_dataset import DEFAULT_OUT_DIR, export_hf_dataset  # noqa: E402


def _stage_static_space() -> Path:
    dist_dir = ROOT / "dist"
    wheels = sorted(dist_dir.glob("kirtis-*.whl"))
    if not wheels:
        subprocess.run(["uv", "build"], cwd=str(ROOT), check=True)
        wheels = sorted(dist_dir.glob("kirtis-*.whl"))
    if not wheels:
        raise FileNotFoundError(f"No built wheel found in {dist_dir}")

    stage_dir = ROOT / "out" / "hf_space_static"
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)
    for src in (ROOT / "space_static").iterdir():
        if src.is_file():
            shutil.copy2(src, stage_dir / src.name)
    shutil.copy2(wheels[-1], stage_dir / wheels[-1].name)
    return stage_dir


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Publish kirtis dataset & Space to Hugging Face Hub.")
    ap.add_argument("--namespace", type=str, default="", help="HF username/org (defaults to whoami)")
    ap.add_argument("--space-sdk", choices=("static", "gradio"), default="static")
    ap.add_argument("--skip-dataset", action="store_true")
    ap.add_argument("--skip-space", action="store_true")
    ap.add_argument("--report", type=Path, help="runner.py report with suites 1, 4, 5, 6 for the dataset card's results section")
    ap.add_argument(
        "--model",
        action="append",
        default=[],
        metavar="NAME=DIR",
        help="Upload DIR to the model repo <namespace>/NAME (files not in DIR are kept); repeatable. "
        "A DIR holding only README.md updates just the model card",
    )
    ap.add_argument(
        "--dataset",
        action="append",
        default=[],
        metavar="NAME=DIR",
        help="Upload DIR (data files and README.md) to the dataset repo <namespace>/NAME; repeatable",
    )
    ap.add_argument("--dry-run", action="store_true", help="List what would be uploaded and where; upload nothing")
    args = ap.parse_args(argv)

    def _name_dirs(specs: list[str], flag: str) -> list[tuple[str, Path]]:
        pairs: list[tuple[str, Path]] = []
        for spec in specs:
            name, sep, folder = spec.partition("=")
            if not sep or not name or not Path(folder).is_dir():
                ap.error(f"{flag} expects NAME=DIR with an existing directory, got {spec!r}")
            pairs.append((name, Path(folder)))
        return pairs

    models = _name_dirs(args.model, "--model")
    datasets = _name_dirs(args.dataset, "--dataset")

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
            "  hf auth login --force\n"
            "Then re-run: python scripts/publish_hf.py",
            file=sys.stderr,
        )
        return 1

    result: dict[str, object] = {"namespace": namespace}

    if args.dry_run:
        plan: dict[str, object] = {}
        if not args.skip_dataset:
            plan[f"dataset {namespace}/kirtis-benchmarks"] = "benchmark suites + dataset card" + (" with results from the report" if args.report else "")
        if not args.skip_space:
            plan[f"space {namespace}/kirtis"] = f"{args.space_sdk} Space"
        for kind, pairs in (("model", models), ("dataset", datasets)):
            for name, folder in pairs:
                plan[f"{kind} {namespace}/{name}"] = sorted(
                    f"{p.relative_to(folder)} ({p.stat().st_size:,} bytes)" for p in folder.rglob("*") if p.is_file()
                )
        print(json.dumps({"namespace": namespace, "would_upload": plan}, ensure_ascii=False, indent=2))
        return 0

    if not args.skip_dataset:
        report = json.loads(args.report.read_text(encoding="utf-8")) if args.report else None
        counts = export_hf_dataset(out_dir=DEFAULT_OUT_DIR, report=report)
        ds_id = f"{namespace}/kirtis-benchmarks"
        api.create_repo(repo_id=ds_id, repo_type="dataset", exist_ok=True)
        api.upload_folder(
            folder_path=str(DEFAULT_OUT_DIR),
            repo_id=ds_id,
            repo_type="dataset",
            commit_message="Update kirtis benchmark suites and measured results",
        )
        result["dataset"] = {
            "url": f"https://huggingface.co/datasets/{ds_id}",
            "counts": counts,
            "files": api.list_repo_files(repo_id=ds_id, repo_type="dataset"),
        }

    if not args.skip_space:
        sp_dir = _stage_static_space() if args.space_sdk == "static" else (ROOT / "space")
        sp_id = f"{namespace}/kirtis"
        api.create_repo(repo_id=sp_id, repo_type="space", space_sdk=args.space_sdk, exist_ok=True)
        api.upload_folder(
            folder_path=str(sp_dir),
            repo_id=sp_id,
            repo_type="space",
            commit_message=f"Deploy kirtis {args.space_sdk} Space with measured statistics",
        )
        runtime = api.get_space_runtime(repo_id=sp_id)
        result["space"] = {
            "url": f"https://huggingface.co/spaces/{sp_id}",
            "sdk": args.space_sdk,
            "stage": getattr(runtime, "stage", None),
            "files": api.list_repo_files(repo_id=sp_id, repo_type="space"),
        }

    for name, folder in models:
        m_id = f"{namespace}/{name}"
        api.create_repo(repo_id=m_id, repo_type="model", exist_ok=True)
        api.upload_folder(
            folder_path=str(folder),
            repo_id=m_id,
            repo_type="model",
            commit_message="Update model card with measured statistics" if {p.name for p in folder.iterdir()} == {"README.md"} else "Upload model and card",
        )
        result.setdefault("models", {})[name] = {  # type: ignore[union-attr]
            "url": f"https://huggingface.co/{m_id}",
            "files": api.list_repo_files(repo_id=m_id, repo_type="model"),
        }

    for name, folder in datasets:
        d_id = f"{namespace}/{name}"
        api.create_repo(repo_id=d_id, repo_type="dataset", exist_ok=True)
        api.upload_folder(folder_path=str(folder), repo_id=d_id, repo_type="dataset", commit_message="Upload dataset and card")
        result.setdefault("datasets", {})[name] = {  # type: ignore[union-attr]
            "url": f"https://huggingface.co/datasets/{d_id}",
            "files": api.list_repo_files(repo_id=d_id, repo_type="dataset"),
        }

    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
