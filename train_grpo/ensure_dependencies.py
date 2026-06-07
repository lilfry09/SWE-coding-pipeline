#!/usr/bin/env python3
"""Dependency checker for the simplified training pipeline."""

from __future__ import annotations

import argparse
import importlib
import subprocess
import sys

from simple_training_utils import load_config


BASE_PACKAGES = [
    {"module": "yaml", "pip": "PyYAML", "required": True, "reason": "YAML config loading"},
    {"module": "torch", "pip": "torch", "required": True, "reason": "model training"},
    {"module": "transformers", "pip": "transformers", "required": True, "reason": "model and tokenizer loading"},
    {"module": "accelerate", "pip": "accelerate", "required": True, "reason": "Trainer single-GPU support"},
    {"module": "peft", "pip": "peft", "required": True, "reason": "LoRA fine-tuning"},
    {"module": "trl", "pip": "trl", "required": True, "reason": "actual SFT/GRPO trainer"},
    {"module": "datasets", "pip": "datasets", "required": False, "reason": "dataset download and evaluation"},
    {"module": "evalplus", "pip": "evalplus", "required": False, "reason": "HumanEval+/MBPP+ post-training evaluation"},
    {"module": "tensorboard", "pip": "tensorboard", "required": False, "reason": "optional Trainer logging backend"},
]


def is_available(module_name: str) -> bool:
    """Return whether a module can be imported."""
    try:
        importlib.import_module(module_name)
        return True
    except Exception:
        return False


def main() -> None:
    parser = argparse.ArgumentParser(description="Check or install simplified training dependencies")
    parser.add_argument("--config", default="config_code_sft_grpo.yaml", help="Path to the active YAML config")
    parser.add_argument("--check", action="store_true", help="Only check dependencies")
    parser.add_argument("--install", action="store_true", help="Install missing dependencies with pip")
    parser.add_argument(
        "--include-optional",
        action="store_true",
        help="When installing, also install missing optional packages",
    )
    parser.add_argument(
        "--profile",
        choices=["train", "evalplus", "sft_code", "grpo_exec", "all"],
        default="train",
        help="Dependency profile to check or install",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    packages = [dict(package) for package in BASE_PACKAGES]
    if args.profile == "evalplus":
        evalplus_required = {"yaml", "torch", "transformers", "peft", "datasets", "evalplus"}
        for package in packages:
            package["required"] = package["module"] in evalplus_required
    elif args.profile == "sft_code":
        sft_required = {"yaml", "torch", "transformers", "accelerate", "peft", "trl", "datasets"}
        for package in packages:
            package["required"] = package["module"] in sft_required
    elif args.profile == "grpo_exec":
        grpo_required = {"yaml", "torch", "transformers", "accelerate", "peft", "trl", "datasets", "evalplus"}
        for package in packages:
            package["required"] = package["module"] in grpo_required
    elif args.profile == "all":
        for package in packages:
            package["required"] = package["module"] != "tensorboard"

    report_to = config.get("training", {}).get("report_to", [])
    if report_to and "tensorboard" in report_to:
        for package in packages:
            if package["module"] == "tensorboard":
                package["required"] = True

    missing_required = []
    missing_optional = []

    print(f"Checking Python dependencies for profile: {args.profile}")
    for package in packages:
        ok = is_available(package["module"])
        status = "ok" if ok else "missing"
        kind = "required" if package["required"] else "optional"
        print(f"  - {package['module']}: {status} ({kind}, {package['reason']})")
        if ok:
            continue
        if package["required"]:
            missing_required.append(package)
        else:
            missing_optional.append(package)

    if args.install:
        to_install = missing_required + (missing_optional if args.include_optional else [])
        if to_install:
            names = [package["pip"] for package in to_install]
            print("")
            print(f"Installing: {' '.join(names)}")
            subprocess.check_call([sys.executable, "-m", "pip", "install", *names])
        else:
            print("")
            print("No packages need installation.")

    if missing_required and not args.install:
        print("")
        print("Missing required dependencies. Re-run with --install to install them.")
        sys.exit(1)

    if missing_optional and not args.install:
        print("")
        print("Optional packages are missing, but the core training path can still run.")


if __name__ == "__main__":
    main()
