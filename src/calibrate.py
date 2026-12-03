import os
import sys
import csv
import json
import judge

LABELS_FILE = "eval/human_labels.csv"


def load_human_labels(path):
    # {"q01": {"verdict": "wrong", "note": "..."}, ...}
    labels = {}
    with open(path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            labels[row["question_id"]] = {
                "verdict": row["human_verdict"].strip(),
                "note": row["note"],
            }
    return labels


def load_judge_grades(path):
    # {"q01": {"verdict": "wrong", "reason": "..."}, ...}
    grades = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            g = json.loads(line)
            grades[g["question_id"]] = {"verdict": g["verdict"], "reason": g["reason"]}
    return grades


def percent(part, whole):
    # Division by zero -> "n/a" instead of a crash.
    if whole == 0:
        return "n/a"
    return f"{part}/{whole} = {round(100 * part / whole)}%"


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    run_dir = sys.argv[1]
    grades_path = os.path.join(run_dir, f"grades_{judge.JUDGE_PROMPT_VERSION}.jsonl")

    human = load_human_labels(LABELS_FILE)
    judged = load_judge_grades(grades_path)

    compared = 0
    agree = 0
    judge_wrong = 0   # judge said wrong
    human_wrong = 0   # you said wrong
    both_wrong = 0    # both said wrong

    for qid, h in human.items():
        j = judged.get(qid)
        if j is None or j["verdict"] is None:
            print(f"{qid}  SKIPPED: no judge verdict for this question")
            continue

        compared += 1
        match = h["verdict"] == j["verdict"]
        if match:
            agree += 1
        if j["verdict"] == "wrong":
            judge_wrong += 1
        if h["verdict"] == "wrong":
            human_wrong += 1
        if h["verdict"] == "wrong" and j["verdict"] == "wrong":
            both_wrong += 1

        mark = "✓" if match else "✗"
        print(f"{qid}  human={h['verdict']:<8} judge={j['verdict']:<8} {mark}")
        if not match:
            print(f"      you:   {h['note']}")
            print(f"      judge: {j['reason']}")
            print()

    print()
    print(f"Judge: {judge.JUDGE_PROMPT_VERSION}")
    print(f"agreement:            {percent(agree, compared)}")
    print(f"precision on 'wrong': {percent(both_wrong, judge_wrong)}   (when the judge says wrong, you agree)")
    print(f"recall on 'wrong':    {percent(both_wrong, human_wrong)}   (when you say wrong, the judge catches it)")
