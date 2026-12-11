import os
import sys
import json
import time
import config
import questions
import dense
import runner
from run_exp2 import build_documents     # the same chunk labels as exp2-4b
from chunk_eval import budget_count, BUDGET

PROMPT_VERSION = "answer_rag_cite_v1"   # the same prompt as 4b: only the chunking changed
SLEEP_S = 30
CHUNK_SETTING = "sections"              # picked by the plan's pre-written rule (best hit @ 7,500; tie -> fewer chunks)


def dense_rank(index, query):
    # The default ranking: dense over every chunk.
    return dense.search(index, query, len(index["chunks"]))


def top_by_budget(index, query, rank=dense_rank):
    # Rank all chunks, then keep the top ones while the total text stays <= BUDGET (the same rule as chunk_eval).
    ranked = rank(index, query)
    n, _chars = budget_count(ranked, BUDGET)
    return ranked[:n]


def run_sections(exp_name, chunk_setting, rank=dense_rank, extra=None):
    # The whole exp5 pipeline for one chunk folder: rank + budget + cite prompt. exp7 and exp7b reuse it.
    # rank: a function (index, question) -> [(chunk, score), ...] best first. Default: dense (exp5, exp7).
    # extra: more fields for retrieval.jsonl (exp7b: the reranker's name and the shortlist size).
    settings = config.load_config()
    index_dir = os.path.join(settings["index_dir"], chunk_setting)

    index = dense.load_index(index_dir)
    all_questions = questions.load_questions(settings["questions_file"])

    # Rank once per question and keep the result: the preview and the run use the same chunks
    # (free for dense, but a reranker takes seconds per question).
    started = time.perf_counter()
    tops = {q["id"]: top_by_budget(index, q["question"], rank) for q in all_questions}
    print(f"ranked {len(tops)} questions in {time.perf_counter() - started:.1f} s")

    # Look before you send: how big will the prompts be? (4b: 5 chunks, ~7,300 chars of documents)
    sizes = [(len(top), len(build_documents(top))) for top in tops.values()]
    print(f"{exp_name}: {(extra or {}).get('method', 'dense')} on {index_dir} ({len(index['chunks'])} chunks), budget {BUDGET:,} chars, "
          f"prompt {PROMPT_VERSION}, sleep {SLEEP_S} s")
    print(f"chunks per prompt:    min {min(n for n, _ in sizes)}, avg {sum(n for n, _ in sizes) / len(sizes):.1f}, "
          f"max {max(n for n, _ in sizes)}")
    print(f"documents per prompt: avg {sum(c for _, c in sizes) // len(sizes):,} chars, max {max(c for _, c in sizes):,} "
          f"(~{max(c for _, c in sizes) // 4:,} tokens)")
    print()

    # make_prompt: like 4b, but the chunks come from the chosen folder and their number follows the budget.
    # Only chunk["text"] goes into the prompt (build_documents); a "context" field is used by search only.
    def rag_prompt(template, q):
        return template.format(documents=build_documents(tops[q["id"]]), question=q["question"])

    run_dir = runner.run(exp_name, PROMPT_VERSION, all_questions, rag_prompt, SLEEP_S)

    # index_dir is recorded: citations.py / grounded.py read it, so they look chunk ids up in THIS folder.
    retrieval_path = os.path.join(run_dir, "retrieval.jsonl")
    with open(retrieval_path, "w", encoding="utf-8") as f:
        for q in all_questions:
            line = {"question_id": q["id"], "method": "dense", "model": index["model_name"],
                    "index_dir": index_dir, "budget": BUDGET, "prompt": PROMPT_VERSION,
                    **(extra or {}),
                    "chunks": [{"chunk_id": c["chunk_id"], "score": round(s, 3)} for c, s in tops[q["id"]]]}
            f.write(json.dumps(line, ensure_ascii=False) + "\n")
    print("saved:", retrieval_path)
    return run_dir


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    run_sections("exp5", CHUNK_SETTING)
