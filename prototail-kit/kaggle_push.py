"""One-command launcher for the verified ProtoTail diagnostic Kaggle kit.

Auto-detects the currently active Kaggle account (via kaggle API / env /
~/.kaggle) so you can switch accounts in your app/CLI and push one run at a time:

    python kaggle_push.py --baseline bacon --dataset-name imagenet100 --imb-ratio 20 --config Prototype_Tailaware
    python kaggle_push.py --baseline bacon --dataset-name imagenet100 --imb-ratio 20 --config Full
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys

KIT = Path(__file__).resolve().parent

CONFIG_TO_MODE = {
    "prototype_tailaware": "prototype-tail",
    "prototype-tail": "prototype-tail",
    "prototype+tail": "prototype-tail",
    "task18": "prototype-tail",
    "full": "full-tail",
    "full-tail": "full-tail",
    "full+tail": "full-tail",
    "task20": "full-tail",
}


def detect_kaggle_username(cli_override: str | None = None) -> str:
    """Return the active Kaggle username without exposing tokens."""
    if cli_override:
        return cli_override.strip().lower()
    for env_var in ("KAGGLE_USERNAME", "KAGGLE_USER_NAME", "KAGGLE_USER"):
        value = os.environ.get(env_var)
        if value:
            return value.strip().lower()
    try:
        import kaggle

        cfg = getattr(kaggle.api, "config_values", {}) or {}
        username = cfg.get("username")
        if username:
            return str(username).strip().lower()
    except Exception:
        pass
    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    if kaggle_json.is_file():
        try:
            data = json.loads(kaggle_json.read_text(encoding="utf-8"))
            if data.get("username"):
                return str(data["username"]).strip().lower()
        except Exception:
            pass
    raise SystemExit(
        "Could not detect active Kaggle username. Sign in via Kaggle CLI/app or pass --kaggle-user <username>."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        required=True,
        help="Prototype_Tailaware (prototype-tail) or Full (full-tail)",
    )
    parser.add_argument("--baseline", default="bacon", choices=["bacon"])
    parser.add_argument(
        "--dataset-name",
        default="imagenet100",
        choices=["imagenet100", "imagenet-100", "imagenet"],
    )
    parser.add_argument("--imb-ratio", type=int, default=20, choices=[20])
    parser.add_argument("--kaggle-user", default=None, help="Override detected Kaggle username")
    parser.add_argument("--tag", default=None, help="Unique run tag (default: UTC YYYYMMDD-HHMMSS)")
    parser.add_argument("--out", type=Path, default=None, help="Output build directory")
    parser.add_argument("--online", action="store_true", help="Pull wrapper from Kaggle before falling back to local snapshot")
    parser.add_argument("--private", action="store_true", help="Keep Kaggle notebook private instead of public")
    parser.add_argument("--dry-run", action="store_true", help="Build and verify 46 files without pushing")
    args = parser.parse_args()

    mode_key = args.config.strip().lower().replace(" ", "")
    mode = CONFIG_TO_MODE.get(mode_key)
    if mode is None:
        raise SystemExit(
            f"Unsupported --config {args.config!r}. Use Prototype_Tailaware or Full."
        )

    owner = detect_kaggle_username(args.kaggle_user)
    tag = args.tag or datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    out_dir = args.out or (KIT / "runs" / tag / mode)
    if out_dir.exists():
        raise SystemExit(f"Output directory already exists: {out_dir}")

    cmd = [
        sys.executable,
        str(KIT / "prepare.py"),
        mode,
        "--owner",
        owner,
        "--tag",
        tag,
        "--out",
        str(out_dir),
    ]
    if not args.online:
        cmd.append("--offline")

    print(f"[Active Kaggle Account] {owner}")
    print(f"[Diagnostic Mode]       {mode} (--config {args.config})")
    subprocess.run(cmd, cwd=KIT, check=True)

    kernel_dir = out_dir / "kernel"
    meta_path = kernel_dir / "kernel-metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["is_private"] = bool(args.private)
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"[Visibility]            {'private' if args.private else 'public'} (is_private={meta['is_private']})")
    slug = f"{owner}/pt-diag-{mode}-{tag}"

    if args.dry_run:
        print(f"[Dry Run] Ready to push: kaggle kernels push -p \"{kernel_dir}\"")
        return

    subprocess.run(["kaggle", "kernels", "push", "-p", str(kernel_dir)], check=True)
    subprocess.run(["kaggle", "kernels", "status", slug], check=True)


if __name__ == "__main__":
    main()
