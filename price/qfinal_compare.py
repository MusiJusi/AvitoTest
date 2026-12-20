"""Compare adding the intent classifier with and without the full-train Q4 adapter."""
import argparse

from .compare import winner, write_predictions
from .data import NONE, VERTICALS
from .eda import table
from .metric import read_answer
from .pilot import error_rows, paired_results, score_row
from .qensemble import vote
from .qfinal_predict import guess, inputs, intent_margin, load_full, predictions
from .qsubmission import DEST, read_json, sha, validate_llm
from .qtrain import write_json


def without_q4(ab, q1, q2, intent):
    """Same fixed margin rules as Q5, using Q1 to recover an exact span."""
    first = guess(q1)
    direct = q2["prediction"]
    base = guess(ab["AB-mix"])
    previous = vote(first, direct, base)
    margin = intent_margin(ab, intent)
    price, price_margin = winner(q1)
    gated = previous
    if previous != NONE and margin <= -2.0:
        gated = NONE
    elif previous == NONE and margin >= 2.0 and price_margin >= -2.0:
        gated = price

    positive = [p for p in (first, direct, base) if p != NONE]
    # Three exact-span models and one binary model yield four existence votes.
    # Resolve a tie in favour of the binary specialist.
    count = len(positive) + int(margin >= 0.)
    accepted = bool(positive) and (count >= 3 or (count == 2 and margin >= 0.))
    factorized = vote(*positive) if accepted else NONE
    return gated, factorized


def collect(split, include_q4=True):
    chats, ab, ab_hash, directory, base = inputs(split)
    q1 = read_json(base / "choice.json")["scores"]
    q2 = read_json(base / "span.json")["scores"]
    validate_llm("choice", chats, ab, q1)
    validate_llm("span", chats, ab, q2)
    intent = load_full(chats, ab, ab_hash, directory, "intent")
    if include_q4:
        _, models, _ = predictions(split, use_intent=True)
    else:
        models = {"stage6": {c.chat_id: vote(guess(q1[c.chat_id]), q2[c.chat_id]["prediction"],
                                             guess(ab[c.chat_id]["AB-mix"])) for c in chats}}
    models["Q3-Q5-gated"], models["Q3-Q5-factorized"] = {}, {}
    for chat in chats:
        k = chat.chat_id
        gated, factorized = without_q4(ab[k], q1[k], q2[k], intent[k])
        models["Q3-Q5-gated"][k] = gated
        models["Q3-Q5-factorized"][k] = factorized
    return chats, models, directory


POLICIES = ("stage6", "Q4-vote", "Q3-Q5-gated", "Q3-Q5-factorized",
            "Q5-gated", "Q5-factorized")


def compare():
    chats, models, directory = collect("val")
    selected = {name: models[name] for name in POLICIES}
    parts = ["# Q5 addition with and without Q4",
             table("Exact macro-F1", ["Variant", *VERTICALS, "Macro-F1"],
                   [score_row(name, chats, p) for name, p in selected.items()]),
             paired_results(chats, selected["stage6"], selected, "Paired comparison with stage 6"),
             table("Errors", ["Variant", "Category", "False positive", "False negative",
                              "Wrong exact text", "Total"], error_rows(chats, selected))]
    text = "\n\n".join(parts) + "\n"
    (directory / "report-final-comparison.md").write_text(text, encoding="utf-8")
    print(text)


def assemble(policies):
    without_q4_policies = {"stage6", "Q3-Q5-gated", "Q3-Q5-factorized"}
    chats, models, directory = collect("test", include_q4=not set(policies) <= without_q4_policies)
    previous = read_answer(DEST / "answer.csv")
    if models["stage6"] != previous:
        raise ValueError("Stage-6 reconstruction changed")
    for name in policies:
        output = directory / name / "answer.csv"
        selected = models[name]
        write_predictions(chats, selected, output)
        info = dict(policy=name, rows=len(chats), sha256=sha(output),
                    changed_vs_stage6=sum(selected[k] != previous[k] for k in previous),
                    categories={v: {"n": sum(c.vertical == v for c in chats),
                                    "changed": sum(c.vertical == v and selected[c.chat_id] != previous[c.chat_id]
                                                   for c in chats)}
                                for v in VERTICALS})
        write_json(output.parent / "stats.json", info)
        print(info, output.resolve(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assemble", nargs="+", choices=POLICIES)
    args = parser.parse_args()
    if args.assemble:
        assemble(args.assemble)
    else:
        compare()
