import os
import sys
import time
from sentence_transformers import CrossEncoder

# A reranker (cross-encoder): reads the question and ONE chunk together and scores how well the chunk answers it.
# Slow (one model pass per pair), so it only re-orders dense search's shortlist.

MODEL_NAME = "BAAI/bge-reranker-base"
MAX_TOKENS = 512          # question + chunk together; anything past this is cut off


def load_reranker():
    # The first time, this downloads the model (~1.1 GB); after that it loads from the cache.
    return CrossEncoder(MODEL_NAME, max_length=MAX_TOKENS)


def reranker_text(chunk):
    # What the answer model reads: the file name + the original text. No context (that's a later test).
    return chunk["source_file"] + "\n\n" + chunk["text"]


def rerank(model, question, candidates):
    # candidates: [(chunk, dense_score), ...] -> [(chunk, reranker_score), ...], best first.
    pairs = [(question, reranker_text(chunk)) for chunk, _score in candidates]
    scores = model.predict(pairs, batch_size=32, show_progress_bar=False)
    order = sorted(range(len(candidates)), key=lambda i: -scores[i])     # sort is stable: ties keep dense order
    return [(candidates[i][0], float(scores[i])) for i in order]


def pair_tokens(model, question, chunk):
    # How many tokens the reranker would need for this pair (before it cuts at MAX_TOKENS).
    return len(model.tokenizer(question, reranker_text(chunk))["input_ids"])


if __name__ == "__main__":
    # Test on one question: dense top 10 next to the reranked top 10.
    sys.stdout.reconfigure(encoding="utf-8")
    import config
    import dense
    import questions

    SHORTLIST = 40                     # the same N as rerank_eval.py
    QID = sys.argv[1] if len(sys.argv) > 1 else "q22"

    settings = config.load_config()
    index = dense.load_index(os.path.join(settings["index_dir"], "sections_ctx"))
    q = {x["id"]: x for x in questions.load_questions(settings["questions_file"])}[QID]

    started = time.perf_counter()
    model = load_reranker()
    print(f"loaded {MODEL_NAME} in {time.perf_counter() - started:.1f} s")
    rerank(model, "warm-up", [(index["chunks"][0], 0.0)])      # the first call is slow; don't time it

    shortlist = dense.search(index, q["question"], SHORTLIST)
    started = time.perf_counter()
    reranked = rerank(model, q["question"], shortlist)
    ms = (time.perf_counter() - started) * 1000
    dense_rank = {chunk["chunk_id"]: r for r, (chunk, _s) in enumerate(shortlist, start=1)}

    print(f"{QID}: {q['question']}")
    print(f"reranking {SHORTLIST} chunks took {ms:.0f} ms")
    print()
    print(f"{'rank':<5} {'dense top 10':<52} {'score':>6}    {'reranked top 10':<52} {'score':>6} {'was':>4}")
    for r in range(10):
        d_chunk, d_score = shortlist[r]
        r_chunk, r_score = reranked[r]
        print(f"{r + 1:<5} {d_chunk['chunk_id']:<52} {d_score:>6.3f}    {r_chunk['chunk_id']:<52} {r_score:>6.3f} "
              f"{dense_rank[r_chunk['chunk_id']]:>4}")

    over = [c["chunk_id"] for c, _s in shortlist if pair_tokens(model, q["question"], c) > MAX_TOKENS]
    print(f"\npairs over {MAX_TOKENS} tokens: {len(over)} of {SHORTLIST}")
