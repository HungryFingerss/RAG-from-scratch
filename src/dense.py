import os
import sys
import json
import numpy as np
from sentence_transformers import SentenceTransformer
import config
import chunker
import questions

# Only questions get this prefix; chunks were embedded without one (embed_index.py).
# It tells bge "this is a question looking for an answer", not "find text that looks like this".
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def load_index(index_dir):
    # Same job as bm25.build_index, but the slow work (embedding the chunks) was already done
    # by embed_index.py, so here we only load it.
    chunks = chunker.load_chunks(index_dir)
    embeddings = np.load(os.path.join(index_dir, "embeddings.npy"))
    with open(os.path.join(index_dir, "embeddings_meta.json"), encoding="utf-8") as f:
        meta = json.load(f)

    # Row i must belong to chunks[i]. If the chunks were rebuilt, the old rows point at the wrong text.
    if meta["chunk_ids"] != [c["chunk_id"] for c in chunks] or len(embeddings) != len(chunks):
        raise ValueError("embeddings are out of date with chunks.jsonl: re-run python src/embed_index.py")

    # The question must be embedded by the SAME model as the chunks, so the name comes from the meta file.
    model = SentenceTransformer(meta["model"])
    return {"chunks": chunks, "embeddings": embeddings, "model": model, "model_name": meta["model"]}


def search(index, query, k):
    # Same interface as bm25.search: returns [(chunk, score), ...], best first.
    q = index["model"].encode(QUERY_PREFIX + query, normalize_embeddings=True)   # 384 numbers
    scores = index["embeddings"] @ q              # one dot product per chunk = cosine similarity (all normalised)
    order = np.argsort(-scores)[:k]               # positions of the k highest scores
    return [(index["chunks"][i], float(scores[i])) for i in order]   # float(): numpy float32 isn't JSON-safe


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    settings = config.load_config()
    index = load_index(settings["index_dir"])

    if len(sys.argv) > 1:
        # python src/dense.py "your question"
        tests = [("you", sys.argv[1])]
    else:
        # The same 3 questions we checked BM25 on, to compare.
        all_questions = questions.load_questions(settings["questions_file"])
        tests = [(q["id"], q["question"]) for q in all_questions if q["id"] in ["q01", "q13", "q19"]]

    for qid, text in tests:
        print(qid, text)
        for chunk, score in search(index, text, 5):
            print(f"  {score:.3f}   {chunk['chunk_id']}")
        print()
