import os
import sys
import json
import time
import config
import corpus
import claude_cli

# Contextual retrieval, step 2: for every chunk in index/sections, Haiku reads the WHOLE document + the chunk
# and writes 1-2 sentences of context. Search will embed context + chunk; the answer model will only see the chunk.
# Deviation from the Anthropic article: we also give the document's name (3 FAQ files never name their own state).

PROMPT_VERSION = "context_v1"
MODEL = "haiku"
SOURCE_DIR = "sections"          # the chunks we add context to (exp5's winner)
TARGET_DIR = "sections_ctx"      # the new folder; index/sections is not touched
TIMEOUT_S = 300                  # a whole law file is ~19,000 tokens, so allow more than the judge's 120 s
LONG_CONTEXT = 500               # characters; longer means Haiku ignored "1-2 sentences"


def read_rows(path):
    # One JSON object per line -> a list, in file order (the order matters: it must match the embeddings).
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    settings = config.load_config()
    source_path = os.path.join(settings["index_dir"], SOURCE_DIR, "chunks.jsonl")
    target_dir = os.path.join(settings["index_dir"], TARGET_DIR)
    target_path = os.path.join(target_dir, "chunks.jsonl")

    chunks = read_rows(source_path)
    documents = corpus.load_corpus(settings["corpus_dir"])
    with open(os.path.join("prompts", PROMPT_VERSION + ".txt"), encoding="utf-8") as f:
        template = f.read()

    # Resume: chunk ids already written are skipped, so a crash or a usage limit costs nothing.
    os.makedirs(target_dir, exist_ok=True)
    done = set()
    if os.path.exists(target_path):
        done = {row["chunk_id"] for row in read_rows(target_path)}
    todo = [c for c in chunks if c["chunk_id"] not in done]
    print(f"{len(chunks)} chunks from {source_path}, {len(done)} already done, {len(todo)} to go "
          f"(model {MODEL}, prompt {PROMPT_VERSION})")

    # The done ones must be the first N chunks in order, or the embeddings won't line up with chunks.jsonl later.
    if [c["chunk_id"] for c in chunks[:len(done)]] != [c["chunk_id"] for c in chunks if c["chunk_id"] in done]:
        sys.exit("the finished chunks are not the first ones in order: delete the output file and start again")

    with open(target_path, "a", encoding="utf-8") as out:     # "a" = append: keep the lines already there
        for number, chunk in enumerate(todo, start=len(done) + 1):
            prompt = template.format(name=chunk["source_file"],
                                     document=documents[chunk["source_file"]],
                                     chunk=chunk["text"])
            started = time.perf_counter()
            reply, error = claude_cli.ask(prompt, MODEL, timeout=TIMEOUT_S)
            seconds = time.perf_counter() - started

            context = (reply or "").strip()
            if error or not context:
                # Stop at the first problem instead of skipping: a usage limit would fail every chunk after it.
                print(f"\nstopped at [{number}/{len(chunks)}] {chunk['chunk_id']}: {error or 'empty reply'}")
                print("run the script again later; it resumes from this chunk")
                sys.exit(1)

            row = dict(chunk)                 # the original fields (chunk_id, source_file, start, end, text, section)
            row["context"] = context
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()                       # on disk now, not when the file closes
            print(f"[{number}/{len(chunks)}] {chunk['chunk_id']}  {seconds:.1f} s  {context[:110]}")

    # Summary over the whole file (this run + earlier runs).
    rows = read_rows(target_path)
    lengths = [len(r["context"]) for r in rows]
    print(f"\ndone: {len(rows)}/{len(chunks)} chunks with context -> {target_path}")
    print(f"context length: min {min(lengths)}, avg {sum(lengths) // len(lengths)}, max {max(lengths)} characters")
    long_ones = [r for r in rows if len(r["context"]) > LONG_CONTEXT]
    for r in long_ones:
        print(f"  long ({len(r['context'])} chars): {r['chunk_id']}")
