import sys
import config
import chunker
import questions
import bm25
import dense

RRF_K = 60    # from the RRF paper (Cormack et al., 2009). Not tuned: tuning it on our 37 questions = fitting the test.
DEPTH = 20    # each search hands over its top 20; fusion re-orders the union (at most 40 chunks)


def combine(chunks, bm25_index, dense_index):
    # The hybrid index is just the two existing indexes side by side.
    # retrieval_eval calls this with the indexes it already built, so all three methods share them.
    return {
        "chunks": chunks,
        "position": {c["chunk_id"]: i for i, c in enumerate(chunks)},   # chunk_id -> place in the file
        "bm25": bm25_index,
        "dense": dense_index,
    }


def load_index(index_dir, tokenizer_name):
    # Both indexes, built/loaded once. BM25 is built from the chunks; dense loads its own copy
    # of the same chunks.jsonl (and checks its embeddings are not out of date).
    chunks = chunker.load_chunks(index_dir)
    return combine(chunks,
                   bm25.build_index(chunks, bm25.TOKENIZERS[tokenizer_name]),
                   dense.load_index(index_dir))


def ranked_lists(index, query):
    # The two top-DEPTH lists, as {chunk_id: rank} (rank 1 = best). Used by search and by the test printout.
    lists = {}
    for name, module in [("bm25", bm25), ("dense", dense)]:
        top = module.search(index[name], query, DEPTH)
        lists[name] = {chunk["chunk_id"]: rank for rank, (chunk, _score) in enumerate(top, start=1)}
    return lists


def search(index, query, k):
    # Same interface as bm25.search and dense.search: [(chunk, score), ...], best first.
    # A chunk outside both top-DEPTH lists is not a candidate, so fewer than k results can come back.
    fused = {}
    # Keyed by chunk_id, not by the chunk dict: BM25 and dense hold two different dicts
    # for the same chunk (equal contents, different objects).
    for ranks in ranked_lists(index, query).values():
        for chunk_id, rank in ranks.items():
            fused[chunk_id] = fused.get(chunk_id, 0.0) + 1 / (RRF_K + rank)

    # Highest fused score first; ties broken by position in the file, so the order never changes between runs.
    order = sorted(fused, key=lambda cid: (-fused[cid], index["position"][cid]))
    return [(index["chunks"][index["position"][cid]], fused[cid]) for cid in order[:k]]


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    settings = config.load_config()
    index = load_index(settings["index_dir"], settings["retrieval_tokenizer"])

    if len(sys.argv) > 1:
        # python src/hybrid.py "your question"
        tests = [("you", sys.argv[1])]
    else:
        # q29, q31: only BM25 found them. q06: dense's near miss (rank 6).
        all_questions = questions.load_questions(settings["questions_file"])
        tests = [(q["id"], q["question"]) for q in all_questions if q["id"] in ["q29", "q31", "q06"]]

    for qid, text in tests:
        lists = ranked_lists(index, text)
        print(qid, text)
        for chunk, score in search(index, text, 5):
            cid = chunk["chunk_id"]
            b = lists["bm25"].get(cid, "-")
            d = lists["dense"].get(cid, "-")
            print(f"  {score:.5f}   {cid:<50} bm25 #{b:<3} dense #{d}")
        print()
