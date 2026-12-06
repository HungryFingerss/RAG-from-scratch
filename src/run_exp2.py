import os
import sys
import json
import config
import chunker
import questions
import bm25
import runner

PROMPT_VERSION = "answer_rag_v1"
SLEEP_S = 30   # ~2,000-2,700 tokens per call, so 2 calls a minute fit under 8,000 TPM


def build_documents(top_chunks):
    # The retrieved chunks, best first, each labelled with its rank, file and chunk number,
    # so the model knows which state a rule comes from.
    parts = []
    for rank, (chunk, score) in enumerate(top_chunks, start=1):
        number = chunk["chunk_id"].split("#")[1]
        parts.append(f"=== [{rank}] {chunk['source_file']}, chunk {number} ===\n{chunk['text']}")
    return "\n\n".join(parts)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    settings = config.load_config()
    k = settings["retrieval_top_k"]
    tokenizer_name = settings["retrieval_tokenizer"]

    chunks = chunker.load_chunks(settings["index_dir"])
    index = bm25.build_index(chunks, bm25.TOKENIZERS[tokenizer_name])
    all_questions = questions.load_questions(settings["questions_file"])

    # Filled by rag_prompt as it goes: question id -> the chunks it was given.
    retrieved = {}

    # make_prompt for exp2: search first, then fill the template with what was found.
    # It reads `index` and `k`, and writes into `retrieved`, from the code around it (a closure).
    def rag_prompt(template, q):
        top = bm25.search(index, q["question"], k)
        retrieved[q["id"]] = [{"chunk_id": c["chunk_id"], "score": round(s, 3)} for c, s in top]
        return template.format(documents=build_documents(top), question=q["question"])

    # Look before you send: settings, questions, and what the first question would get.
    print(f"exp2: BM25, tokenizer {tokenizer_name}, top {k} chunks, prompt {PROMPT_VERSION}, sleep {SLEEP_S} s")
    print(f"index: {len(chunks)} chunks from {settings['index_dir']}")
    print(f"questions ({len(all_questions)}): {' '.join(q['id'] for q in all_questions)}")
    first = all_questions[0]
    preview = bm25.search(index, first["question"], k)
    preview_chars = len(build_documents(preview))
    print(f"{first['id']} would get: {', '.join(c['chunk_id'] for c, s in preview)}")
    print(f"   documents: {preview_chars:,} chars, ~{preview_chars // 4:,} tokens (estimate)")
    print()

    run_dir = runner.run("exp2", PROMPT_VERSION, all_questions, rag_prompt, SLEEP_S)

    # Save what each question was given, next to its traces (for the 2x2 table and for debugging).
    retrieval_path = os.path.join(run_dir, "retrieval.jsonl")
    with open(retrieval_path, "w", encoding="utf-8") as f:
        for q in all_questions:
            line = {"question_id": q["id"], "tokenizer": tokenizer_name, "k": k,
                    "chunks": retrieved.get(q["id"], [])}
            f.write(json.dumps(line, ensure_ascii=False) + "\n")
    print("saved:", retrieval_path)
