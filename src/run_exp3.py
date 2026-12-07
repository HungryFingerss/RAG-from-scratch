import os
import sys
import json
import config
import questions
import dense
import runner
from run_exp2 import build_documents   # the same chunk labels as exp2: only the search changes

PROMPT_VERSION = "answer_rag_v1"
SLEEP_S = 30   # same size prompts as exp2 (5 chunks of ~1,500 chars), so the same pause fits 8,000 TPM


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    settings = config.load_config()
    k = settings["retrieval_top_k"]

    index = dense.load_index(settings["index_dir"])
    all_questions = questions.load_questions(settings["questions_file"])

    # Filled by rag_prompt as it goes: question id -> the chunks it was given.
    retrieved = {}

    # make_prompt for exp3: the same as exp2, but the search is dense instead of BM25.
    def rag_prompt(template, q):
        top = dense.search(index, q["question"], k)
        retrieved[q["id"]] = [{"chunk_id": c["chunk_id"], "score": round(s, 3)} for c, s in top]
        return template.format(documents=build_documents(top), question=q["question"])

    # Look before you send: settings, questions, and what the first question would get.
    print(f"exp3: dense ({index['model_name']}), top {k} chunks, prompt {PROMPT_VERSION}, sleep {SLEEP_S} s")
    print(f"index: {len(index['chunks'])} chunks from {settings['index_dir']}")
    print(f"questions ({len(all_questions)}): {' '.join(q['id'] for q in all_questions)}")
    first = all_questions[0]
    preview = dense.search(index, first["question"], k)
    preview_chars = len(build_documents(preview))
    print(f"{first['id']} would get: {', '.join(c['chunk_id'] for c, s in preview)}")
    print(f"   documents: {preview_chars:,} chars, ~{preview_chars // 4:,} tokens (estimate)")
    print()

    run_dir = runner.run("exp3", PROMPT_VERSION, all_questions, rag_prompt, SLEEP_S)

    # Save what each question was given, next to its traces (for the 2x2 table and for debugging).
    retrieval_path = os.path.join(run_dir, "retrieval.jsonl")
    with open(retrieval_path, "w", encoding="utf-8") as f:
        for q in all_questions:
            line = {"question_id": q["id"], "method": "dense", "model": index["model_name"], "k": k,
                    "chunks": retrieved.get(q["id"], [])}
            f.write(json.dumps(line, ensure_ascii=False) + "\n")
    print("saved:", retrieval_path)
