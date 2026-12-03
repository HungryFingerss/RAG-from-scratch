import os
import sys
import json
import config
import questions
import checks
import judge

SETTINGS = config.load_config()
JUDGE_VERSION = judge.JUDGE_PROMPT_VERSION
ANSWERABLE_TYPES = ["exact", "paraphrase", "multi"]


def build_evidence(q):
    # Some multi questions have a second evidence passage. Give the judge both.
    if q["evidence_2"].strip():
        return q["evidence"] + "\n\n" + q["evidence_2"]
    return q["evidence"]


def grade_run(traces, golden, grades_path):
    # Start a fresh grades file for this judge version (same judge = safe to replace).
    open(grades_path, "w", encoding="utf-8").close()

    grades = []
    for t in traces:
        q = golden[t["question_id"]]
        result = checks.run_checks(t)

        grade = {
            "question_id": t["question_id"],
            "type": t["type"],
            "has_error": result["has_error"],
            "is_empty": result["is_empty"],
            "refused": result["refused"],
            "verdict": None,
            "reason": None,
            "judge_error": "",
            "judge_prompt_version": JUDGE_VERSION,
            "judge_model": SETTINGS["judge_model"],
        }

        if result["has_error"] or result["is_empty"]:
            grade["judge_error"] = "not graded: no answer"
            progress = "not graded (no answer)"
        elif t["type"] == "none":
            # No golden answer to compare with: the refused check is the grade.
            progress = "refused" if result["refused"] else "answered"
        else:
            verdict = judge.judge(q["question"], q["answer"], build_evidence(q), t["answer"])
            grade["verdict"] = verdict["verdict"]
            grade["reason"] = verdict["reason"]
            grade["judge_error"] = verdict["judge_error"]
            progress = verdict["verdict"] or "JUDGE ERROR"

        # Write as we go, so a crash keeps the grades done so far.
        with open(grades_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(grade, ensure_ascii=False) + "\n")
        grades.append(grade)

        print(f"{t['question_id']}  {t['type']:<10}  {progress}")

    return grades


def build_report(run_dir, traces, grades):
    lines = []
    lines.append(f"# Report: {os.path.basename(run_dir)}")
    lines.append("")
    lines.append(f"Judge: {JUDGE_VERSION} ({SETTINGS['judge_model']})")
    lines.append("")
    lines.append("| type | correct | partial | wrong | refused | not graded |")
    lines.append("|---|---|---|---|---|---|")

    for qtype in ANSWERABLE_TYPES:
        rows = [g for g in grades if g["type"] == qtype]
        counts = []
        for verdict in judge.VERDICTS:
            counts.append(sum(1 for g in rows if g["verdict"] == verdict))
        not_graded = sum(1 for g in rows if g["verdict"] is None)
        cells = " | ".join(str(c) for c in counts)
        lines.append(f"| {qtype} ({len(rows)}) | {cells} | {not_graded} |")

    none_rows = [g for g in grades if g["type"] == "none"]
    none_refused = sum(1 for g in none_rows if g["refused"])
    lines.append("")
    lines.append(f"none ({len(none_rows)}): refused {none_refused} / {len(none_rows)}")

    # Averages only over successful calls: a failed call's None is not a zero.
    ok = [t for t in traces if t["error"] == ""]
    lines.append("")
    if ok:
        avg_in = round(sum(t["prompt_tokens"] for t in ok) / len(ok))
        avg_out = round(sum(t["completion_tokens"] for t in ok) / len(ok))
        avg_ms = round(sum(t["latency_ms"] for t in ok) / len(ok))
        lines.append(f"avg prompt tokens {avg_in} | avg completion tokens {avg_out} | avg latency {avg_ms} ms")
    lines.append(f"successful calls: {len(ok)} / {len(traces)}")

    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    run_dir = sys.argv[1]

    with open(os.path.join(run_dir, "traces.jsonl"), encoding="utf-8") as f:
        traces = [json.loads(line) for line in f]

    golden = {q["id"]: q for q in questions.load_questions(SETTINGS["questions_file"])}

    grades_path = os.path.join(run_dir, f"grades_{JUDGE_VERSION}.jsonl")
    grades = grade_run(traces, golden, grades_path)

    report = build_report(run_dir, traces, grades)
    report_path = os.path.join(run_dir, f"report_{JUDGE_VERSION}.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report)

    print()
    print(report)
    print("grades:", grades_path)
    print("report:", report_path)
