import os
import sys
import csv
import random
import config
from citations import load_jsonl, run_chunks
from grounded import label, GROUNDED_PROMPT_VERSION

SETTINGS = config.load_config()
LABELS_FILE = "eval/grounded_labels.csv"
READ_FILE = "eval/grounded_calibration.md"
N_GROUNDED = 5   # all judge-NOT-grounded answers + this many judge-grounded ones
SEED = 7         # fixed, so the same 16 come out every time

RULE = """**Rule** (the same one the judge used):
- **grounded = yes**: every fact sentence is in, or directly follows from, the documents it cites. Rewording is fine.
- **grounded = no**: at least one sentence states a number, place, condition, time limit or conclusion its cited documents don't say.
  A sentence marked *(no citation)* counts as not supported.
- Check each sentence **only against the documents it cites**. Ignore whether it is true."""


def pick_items(grounded_rows):
    # All the answers the judge called not grounded + N_GROUNDED it called grounded, shuffled into A01, A02, ...
    judged = [r for r in grounded_rows.values() if r["grounded"] is not None]
    not_grounded = [r["question_id"] for r in judged if not r["grounded"]]
    grounded = sorted(r["question_id"] for r in judged if r["grounded"])
    rng = random.Random(SEED)
    chosen = not_grounded + rng.sample(grounded, N_GROUNDED)
    rng.shuffle(chosen)
    return [(f"A{i:02d}", qid) for i, qid in enumerate(chosen, start=1)]


def make(run_dir):
    if os.path.exists(LABELS_FILE):
        with open(LABELS_FILE, encoding="utf-8") as f:
            if any(row["human_grounded"].strip() for row in csv.DictReader(f)):
                sys.exit(f"STOP: {LABELS_FILE} already has labels. Delete it yourself if you really want to start again.")

    grounded_rows = load_jsonl(os.path.join(run_dir, f"{GROUNDED_PROMPT_VERSION}.jsonl"))
    cites = load_jsonl(os.path.join(run_dir, "citations.jsonl"))
    retrieval = load_jsonl(os.path.join(run_dir, "retrieval.jsonl"))
    traces = load_jsonl(os.path.join(run_dir, "traces.jsonl"))
    _index_dir, chunk_by_id = run_chunks(retrieval, SETTINGS["index_dir"])
    items = pick_items(grounded_rows)

    lines = [f"# Groundedness check: {os.path.basename(run_dir)}", "", RULE, ""]
    for item, qid in items:
        given = [chunk_by_id[c["chunk_id"]] for c in retrieval[qid]["chunks"]]
        facts = [s for s in cites[qid]["sentences"] if s["fact"]]
        lines += ["---", "", f"## {item}", "", f"**Question:** {traces[qid]['question']}", "", "**Sentences to check:**", ""]
        for n, s in enumerate(facts, start=1):
            mark = ", ".join(f"[{c}]" for c in s["cites"]) if s["cites"] else "*(no citation)*"
            lines.append(f"{n}. {mark} {s['text']}")
        lines += ["", "**Cited documents:**", ""]
        for c in sorted({c for s in facts for c in s["cites"] if 1 <= c <= len(given)}):
            lines += ["```", label(c, given[c - 1]), "```", ""]

    with open(READ_FILE, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    with open(LABELS_FILE, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        # No question id here: you have seen which ids the judge flagged. compare() rebuilds item -> id from SEED.
        w.writerow(["item", "human_grounded", "note"])
        for item, _qid in items:
            w.writerow([item, "", ""])
    print(f"{len(items)} answers to label")
    print("read: ", READ_FILE)
    print("label:", LABELS_FILE, "(human_grounded = yes / no, note = which sentence fails and why)")


def compare(run_dir):
    grounded_rows = load_jsonl(os.path.join(run_dir, f"{GROUNDED_PROMPT_VERSION}.jsonl"))
    with open(LABELS_FILE, encoding="utf-8") as f:
        labels = [row for row in csv.DictReader(f)]
    missing = [r["item"] for r in labels if r["human_grounded"].strip().lower() not in ("yes", "no")]
    if missing:
        sys.exit(f"STOP: no yes/no label for {missing}")

    qid_of = dict(pick_items(grounded_rows))   # the same SEED gives the same items as make()
    pairs = []   # (item, qid, human says grounded, judge says grounded, note)
    for r in labels:
        qid = qid_of[r["item"]]
        pairs.append((r["item"], qid, r["human_grounded"].strip().lower() == "yes",
                      grounded_rows[qid]["grounded"], r["note"]))

    agree = sum(1 for _, _, h, j, _ in pairs if h == j)
    judge_no = [p for p in pairs if not p[3]]
    judge_yes = [p for p in pairs if p[3]]
    print(f"agreement: {agree}/{len(pairs)}")
    print(f"judge says NOT grounded ({len(judge_no)}): you agree on {sum(1 for p in judge_no if not p[2])}"
          f"  -> the rest are false alarms (a guard would block them)")
    print(f"judge says grounded     ({len(judge_yes)}): you agree on {sum(1 for p in judge_yes if p[2])}"
          f"  -> the rest are misses (a guard would let them through)")

    print()
    print(f"{'item':<5} {'q':<4} {'verdict':<8} {'judge':<13} {'you':<13}")
    for item, qid, h, j, _ in pairs:
        g = grounded_rows[qid]
        mark = "" if h == j else "   <- disagree"
        print(f"{item:<5} {qid:<4} {str(g['verdict']):<8} {'grounded' if j else 'NOT grounded':<13} "
              f"{'grounded' if h else 'NOT grounded':<13}{mark}")

    for item, qid, h, j, note in pairs:
        if h == j:
            continue
        print(f"\n=== {item} ({qid}): judge {'grounded' if j else 'NOT grounded'}, you {'grounded' if h else 'NOT grounded'}")
        print(f"  your note: {note}")
        for s in grounded_rows[qid]["sentences"]:
            print(f"  {'ok' if s['supported'] else 'x '} {s['cites']} {s['text'][:100]}")
            if not s["supported"]:
                print(f"       judge: {s['reason']}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    mode, run_dir = sys.argv[1], sys.argv[2]
    if mode == "make":
        make(run_dir)
    elif mode == "compare":
        compare(run_dir)
    else:
        sys.exit("usage: python src/calibrate_grounded.py make|compare <run_dir>")
