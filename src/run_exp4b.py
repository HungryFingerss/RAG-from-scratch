import os
import sys
import glob
import json
import config
import questions
import dense
import runner
from run_exp2 import build_documents   # the same chunk labels as exp2 and exp3

PROMPT_VERSION = "answer_rag_cite_v1"
SLEEP_S = 30   # the cite prompt adds ~50 tokens to exp3's ~1,800, so the same pause fits 8,000 TPM
BASELINE = "exp3"   # 4b vs exp3 = only the prompt changed, IF retrieval is identical (checked below)


def load_baseline_retrieval(runs_dir, exp_name):
    # The retrieval.jsonl of the latest run of exp_name: question id -> [chunk ids, best first].
    run_dirs = sorted(glob.glob(os.path.join(runs_dir, f"*_{exp_name}")))
    if not run_dirs:
        raise FileNotFoundError(f"no {exp_name} run in {runs_dir}")
    path = os.path.join(run_dirs[-1], "retrieval.jsonl")
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    return path, {r["question_id"]: [c["chunk_id"] for c in r["chunks"]] for r in rows}


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    settings = config.load_config()
    k = settings["retrieval_top_k"]

    index = dense.load_index(settings["index_dir"])
    all_questions = questions.load_questions(settings["questions_file"])

    # Check before paying: every question must get the same chunks, in the same order, as in exp3.
    # Only chunk ids are compared, not scores (0.72310 vs 0.72311 doesn't matter, a different chunk does).
    baseline_path, baseline = load_baseline_retrieval(settings["runs_dir"], BASELINE)
    different = []
    for q in all_questions:
        now = [c["chunk_id"] for c, s in dense.search(index, q["question"], k)]
        if now != baseline.get(q["id"]):
            different.append((q["id"], baseline.get(q["id"]), now))
    print(f"retrieval vs {BASELINE} ({baseline_path}):")
    if different:
        for qid, before, now in different:
            print(f"  {qid}  {BASELINE}: {before}")
            print(f"  {qid}  now:  {now}")
        print(f"STOP: {len(different)} question(s) would get different chunks, so 4b vs {BASELINE} would not be one change.")
        sys.exit(1)
    print(f"  {len(all_questions)}/{len(all_questions)} questions get the same {k} chunks in the same order")
    print()

    # Filled by rag_prompt as it goes: question id -> the chunks it was given.
    retrieved = {}

    # make_prompt for exp4b: exactly exp3's, only the template (PROMPT_VERSION) is different.
    def rag_prompt(template, q):
        top = dense.search(index, q["question"], k)
        retrieved[q["id"]] = [{"chunk_id": c["chunk_id"], "score": round(s, 3)} for c, s in top]
        return template.format(documents=build_documents(top), question=q["question"])

    print(f"exp4b: dense ({index['model_name']}), top {k} chunks, prompt {PROMPT_VERSION}, sleep {SLEEP_S} s")
    print(f"questions ({len(all_questions)}): {' '.join(q['id'] for q in all_questions)}")
    print()

    run_dir = runner.run("exp4b", PROMPT_VERSION, all_questions, rag_prompt, SLEEP_S)

    # Save what each question was given, next to its traces (for the citation checks and the 2x2).
    retrieval_path = os.path.join(run_dir, "retrieval.jsonl")
    with open(retrieval_path, "w", encoding="utf-8") as f:
        for q in all_questions:
            line = {"question_id": q["id"], "method": "dense", "model": index["model_name"], "k": k,
                    "prompt": PROMPT_VERSION, "chunks": retrieved.get(q["id"], [])}
            f.write(json.dumps(line, ensure_ascii=False) + "\n")
    print("saved:", retrieval_path)
