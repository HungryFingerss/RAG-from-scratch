import sys
import rerank
from run_exp5 import run_sections, dense_rank
from rerank_eval import reranked_list, N

# exp7b = exp7a + a reranker: dense ranks the contextualized chunks, the top N (40) are re-ordered by
# bge-reranker-base (reading the question + file name + chunk text), then the 7,500 budget is filled from the new order.
# Folder, budget, prompt and labels are the same as exp7a, so only the ORDER changed.

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    model = rerank.load_reranker()

    def rerank_rank(index, query):
        return reranked_list(model, query, dense_rank(index, query), N)

    run_sections("exp7b", "sections_ctx", rank=rerank_rank,
                 extra={"method": "dense+rerank", "reranker": rerank.MODEL_NAME, "shortlist": N})
