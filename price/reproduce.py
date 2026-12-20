"""Reproduce the final Stepik submission using the original experiment commands."""
import argparse
from pathlib import Path
import subprocess
import sys


ANSWER = Path("artifacts/stage7/test/final/answer.csv")
STAGES = {
    "download": (
        "fetch_encoders modern",
        "fetch_encoders large",
        "fetch_qwen",
    ),
    "train": (
        "strong modern --folds 1 2 3 4 5 --save --predict-val",
        "strong large --folds 1 2 3 4 5 --save --predict-val",
        "compare --full modern-joint-384-seed42 --partner large-joint-384-seed42 "
        "--out artifacts/strong/cv.md --with-val",
        "nested --outer 1 --models modern large",
        "qtrain --outer 1",
        "qspan --outer 1",
        "qfinal choice",
        "qfinal intent",
    ),
    "validate": (
        "qfinal_predict old-choice --split val",
        "qfinal_predict old-span --split val",
        "qfinal_predict choice --split val",
        "qfinal_predict reverse --split val",
        "qfinal_predict intent --split val",
        "refine --split val",
    ),
    "predict": (
        "qsubmission encoders",
        "qsubmission choice --budget 2048",
        "qsubmission span --budget 2048",
        "qfinal_predict choice --split test",
        "qfinal_predict reverse --split test",
        "qfinal_predict intent --split test",
    ),
    "assemble": (
        "qsubmission assemble",
        "qfinal_compare --assemble Q3-Q5-gated",
        "postprocess --split test",
        "refine --split test",
        f"metric test.csv {ANSWER.as_posix()} --check-only",
    ),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("all", *STAGES))
    parser.add_argument("--dry-run", action="store_true", help="Print commands without executing them")
    args = parser.parse_args()
    stages = STAGES if args.stage == "all" else (args.stage,)
    if not args.dry_run and args.stage != "download":
        required = ["train.csv", "val.csv"]
        if args.stage in ("all", "predict", "assemble"):
            required.append("test.csv")
        missing = [name for name in required if not Path(name).is_file()]
        if missing:
            parser.error("Missing input files in project root: " + ", ".join(missing))

    for stage in stages:
        print(f"\n[{stage}]", flush=True)
        for command in STAGES[stage]:
            print(f"python -m price.{command}", flush=True)
            if not args.dry_run:
                # Release GPU memory between models and stop at the first failed step.
                subprocess.run([sys.executable, "-X", "utf8", "-u", "-m",
                                *("price." + command).split()], check=True)
    if "assemble" in stages and not args.dry_run:
        print(ANSWER.resolve())


if __name__ == "__main__":
    main()
