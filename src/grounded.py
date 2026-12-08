import os
import sys
import json
import config
import corpus
import questions
import claude_cli
from citations import load_jsonl, pct, run_chunks
from retrieval_eval import evidence_rank

SETTINGS = config.load_config()
GROUNDED_PROMPT_VERSION = "grounded_v1"

with open(f"prompts/{GROUNDED_PROMPT_VERSION}.txt", encoding="utf-8") as f:
    TEMPLATE = f.read()


def label(number, chunk):
    # The same label the answer model saw (run_exp2.build_documents), with the ORIGINAL number.
    return f"=== [{number}] {chunk['source_file']}, chunk {chunk['chunk_id'].split('#')[1]} ===\n{chunk['text']}"


def judge_sentences(to_check, given_chunks):
    # to_check: [(n, sentence)] that all have citations. One Claude call for the whole answer.
    # Returns ({n: {"supported", "reason"}}, "") or (None, "error message").
    cited = sorted({c for _, s in to_check for c in s["cites"] if 1 <= c <= len(given_chunks)})
    documents = "\n\n".join(label(c, given_chunks[c - 1]) for c in cited)   # only the cited documents
    lines = "\n".join(f"{n}. (cites {', '.join(f'[{c}]' for c in s['cites'])}) {s['text']}" for n, s in to_check)
    prompt = TEMPLATE.format(documents=documents, sentences=lines)

    reply, error = claude_cli.ask(prompt, SETTINGS["judge_model"])
    if error:
        return None, error
    data, error = claude_cli.cut_json(reply)
    if error:
        return None, error

    # Every sentence must come back exactly once, with a true/false verdict.
    results = {}
    for item in data.get("sentences", []):
        if isinstance(item.get("supported"), bool):
            results[item.get("n")] = {"supported": item["supported"], "reason": item.get("reason")}
    expected = {n for n, _ in to_check}
    if set(results) != expected:
        return None, f"reply does not cover sentences {sorted(expected)}: {reply}"
    return results, ""


def check_answer(row, given_chunks):
    # All fact sentences of one answer -> supported or not. Uncited facts are not sent to the judge.
    facts = [s for s in row["sentences"] if s["fact"]]
    numbered = list(enumerate(facts, start=1))
    to_check = [(n, s) for n, s in numbered if s["cites"]]

    verdicts, error = ({}, "") if not to_check else judge_sentences(to_check, given_chunks)
    if error:
        return {"grounded": None, "sentences": [], "judge_error": error}

    sentences = []
    for n, s in numbered:
        if s["cites"]:
            v = verdicts[n]
        else:
            v = {"supported": False, "reason": "no citation"}
        sentences.append({"n": n, "text": s["text"], "cites": s["cites"], **v})
    return {"grounded": all(s["supported"] for s in sentences), "sentences": sentences, "judge_error": ""}


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    run_dir = sys.argv[1]

    texts = corpus.load_corpus(SETTINGS["corpus_dir"])
    golden = {q["id"]: q for q in questions.load_questions(SETTINGS["questions_file"])}
    cites = load_jsonl(os.path.join(run_dir, "citations.jsonl"))      # made by citations.py
    retrieval = load_jsonl(os.path.join(run_dir, "retrieval.jsonl"))
    index_dir, chunk_by_id = run_chunks(retrieval, SETTINGS["index_dir"])   # this run's own chunks
    grades = load_jsonl(os.path.join(run_dir, "grades_judge_v2.jsonl"))

    out_path = os.path.join(run_dir, f"{GROUNDED_PROMPT_VERSION}.jsonl")
    open(out_path, "w", encoding="utf-8").close()   # fresh file; written as we go, so a crash keeps what's done

    rows = {}
    for qid, row in cites.items():
        given = [chunk_by_id[c["chunk_id"]] for c in retrieval[qid]["chunks"]]
        g = check_answer(row, given)
        g.update({"question_id": qid, "type": row["type"], "verdict": row["verdict"],
                  "prompt_version": GROUNDED_PROMPT_VERSION, "judge_model": SETTINGS["judge_model"]})
        with open(out_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(g, ensure_ascii=False) + "\n")
        rows[qid] = g

        status = "JUDGE ERROR" if g["grounded"] is None else ("grounded" if g["grounded"] else "NOT grounded")
        print(f"{qid}  {str(row['verdict']):<8} {status}")
        if g["judge_error"]:
            print(f"      {g['judge_error'][:200]}")
        for s in g["sentences"]:
            if not s["supported"]:
                print(f"      x {s['cites']} {s['text'][:110]}")
                print(f"        reason: {s['reason']}")

    # ---- the four layers (32 answerable questions) ----
    answerable = [q for q in golden.values() if q["type"] != "none"]
    # Retrieval hit = the chunks the model got TOGETHER contain all the evidence (the cover metric, as chunk_eval).
    hits = sum(1 for q in answerable
               if evidence_rank([(chunk_by_id[c["chunk_id"]], None) for c in retrieval[q["id"]]["chunks"]], q, texts) is not None)

    answered = [r for r in cites.values() if r["type"] != "none"]
    n_cites = sum(len(s["cites"]) for r in answered for s in r["sentences"])
    n_invalid = sum(len(r["invalid"]) for r in answered)
    facts = sum(r["fact_sentences"] for r in answered)
    cited = sum(r["cited_fact_sentences"] for r in answered)
    retrieved = [r for r in answered if r["evidence_retrieved"]]
    judged = [r for r in rows.values() if r["grounded"] is not None and r["type"] != "none"]
    verdict_of = lambda qid: grades[qid]["verdict"] or ("refused" if grades[qid]["refused"] else None)
    count = lambda v: sum(1 for q in answerable if verdict_of(q["id"]) == v)
    nones = [g for g in grades.values() if g["type"] == "none"]

    print()
    print(f"=== four layers: {os.path.basename(run_dir)} ===")
    print(f"retrieval     evidence in the prompt         {pct(hits, len(answerable))}   (chunks from {index_dir})")
    print(f"citation      valid                          {pct(n_cites - n_invalid, n_cites)}")
    print(f"              fact sentences cited           {pct(cited, facts)}")
    print(f"              cites the evidence chunk       {pct(sum(1 for r in retrieved if r['cites_evidence']), len(retrieved))}")
    print(f"groundedness  answers fully supported        {pct(sum(1 for r in judged if r['grounded']), len(judged))}"
          f"   (judge errors: {sum(1 for r in rows.values() if r['grounded'] is None)})")
    print(f"correctness   correct / partial / wrong / refused   "
          f"{count('correct')} / {count('partial')} / {count('wrong')} / {count('refused')}   "
          f"none refused {sum(1 for g in nones if g['refused'])}/{len(nones)}")

    # ---- verdict x grounded ----
    print()
    print(f"{'verdict':<9} {'grounded':>9} {'not grounded':>13}")
    for v in ["correct", "partial", "wrong"]:
        group = [r for r in judged if r["verdict"] == v]
        print(f"{v:<9} {sum(1 for r in group if r['grounded']):>9} {sum(1 for r in group if not r['grounded']):>13}")

    # ---- the diagnostic: wrong answers only ----
    print()
    print("wrong answers: misled (grounded: the text says it) or invented (not grounded)?")
    for r in judged:
        if r["verdict"] == "wrong":
            kind = "misled   (grounded)" if r["grounded"] else "invented (not grounded)"
            print(f"  {r['question_id']}  {kind}")
    print("saved:", out_path)
