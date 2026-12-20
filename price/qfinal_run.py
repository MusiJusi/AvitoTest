"""Sequential deadline pipeline. Run each GPU stage in a fresh Python process."""
import argparse
from pathlib import Path
import subprocess
import sys
import time

from .data import read_chats
from .metric import evaluate, macro_f1, read_answer
from .qfinal import OUT
from .qtrain import write_json


def run(name, module, *args):
    log = OUT / f"{name}.log"
    print(time.strftime("%H:%M:%S"), "START", name, flush=True)
    with log.open("ab") as stream:
        subprocess.run([sys.executable, "-X", "utf8", "-u", "-m", module, *args],
                       stdout=stream, stderr=subprocess.STDOUT, check=True)
    print(time.strftime("%H:%M:%S"), "DONE", name, flush=True)


def infer(split, mode):
    run(f"{split}-{mode}", "price.qfinal_predict", mode, "--split", split)


def evaluate_policy(names):
    chats = read_chats(Path("val.csv"), labeled=True)
    return {name: macro_f1(evaluate(chats, read_answer(OUT / "val" / f"{name}.csv")))
            for name in names}


def pick_choice():
    scores = evaluate_policy(("stage6", "Q4-vote", "Q4-TTA", "Q4-forward"))
    best = "Q4-vote" if scores["Q4-vote"] > scores["stage6"] else "stage6"
    if scores["Q4-TTA"] >= scores[best] + .005:
        best = "Q4-TTA"
    print("Q4 validation", scores, "selected", best, flush=True)
    write_json(OUT / "choice-policy.json", dict(policy=best, scores=scores))
    return best


def pick_final(choice_policy):
    scores = evaluate_policy((choice_policy, "Q5-gated", "Q5-factorized"))
    best = choice_policy
    if scores["Q5-gated"] > scores[best]:
        best = "Q5-gated"
    if scores["Q5-factorized"] >= scores[best] + .005:
        best = "Q5-factorized"
    print("Q5 validation", scores, "selected", best, flush=True)
    write_json(OUT / "final-policy.json", dict(policy=best, scores=scores))
    return best


def pipeline(choice_only):
    if not (OUT / "choice" / "trained.json").is_file():
        raise RuntimeError("The Q4 adapter must finish training before starting inference")
    for mode in ("choice", "reverse", "old-choice", "old-span"):
        infer("val", mode)
    run("report-choice", "price.qfinal_predict", "report")
    choice_policy = pick_choice()
    for mode in ("choice", "reverse"):
        infer("test", mode)
    run("assemble-choice", "price.qfinal_predict", "assemble", "--policy", choice_policy)
    if choice_only:
        return
    run("intent-train", "price.qfinal", "intent")
    infer("val", "intent")
    run("report-intent", "price.qfinal_predict", "report", "--with-intent")
    final_policy = pick_final(choice_policy)
    infer("test", "intent")
    run("assemble-final", "price.qfinal_predict", "assemble", "--with-intent", "--policy", final_policy)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--choice-only", action="store_true")
    args = parser.parse_args()
    pipeline(args.choice_only)
