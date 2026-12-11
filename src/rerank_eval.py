import os
import sys
import time
import config
import corpus
import questions
import dense
import rerank
from retrieval_eval import evidence_rank, is_hit
from chunk_eval import budget_count, BUDGET

# Mini plan 9: dense alone vs dense top N -> reranker, on index/sections_ctx, at the 7,500-character budget.
#   python src/rerank_eval.py ceiling   -> dense hit@10/20/30/50 only (free, no reranker): apply your N rule
#   python src/rerank_eval.py           -> the full comparison (needs N below)

FOLDER = "sections_ctx"
CEILING_KS = [10, 20, 30, 50]
N = 40                   # the shortlist size: set it from your rule after the ceiling run
KS = [1, 3, 5, 10]
FOCUS = ["q10", "q12", "q17", "q22", "q31"]


def reranked_list(model, question, ranked, n):
    # The reranked top n, then the rest in dense order (so a rank past n still means something).
    return rerank.rerank(model, question, ranked[:n]) + ranked[n:]


def summary_row(name, per_q, ids):
    cells = "".join(f"{sum(1 for i in ids if is_hit(per_q[i]['rank'], k)):>6}" for k in KS)
    hits = sum(1 for i in ids if per_q[i]["budget_hit"])
    avg_n = sum(per_q[i]["n_budget"] for i in ids) / len(ids)
    print(f"{name:<16}{cells}{hits:>9} {avg_n:>6.1f}")


def evaluate(ranked, q, texts):
    rank = evidence_rank(ranked, q, texts)              # metric: cover
    n, _chars = budget_count(ranked, BUDGET)
    return {"rank": rank, "n_budget": n, "budget_hit": is_hit(rank, n)}


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    settings = config.load_config()
    texts = corpus.load_corpus(settings["corpus_dir"])
    all_questions = questions.load_questions(settings["questions_file"])
    answerable = [q for q in all_questions if q["type"] != "none"]
    ids = [q["id"] for q in answerable]
    index = dense.load_index(os.path.join(settings["index_dir"], FOLDER))

    # Dense ranks every chunk once per question.
    dense_ranked = {q["id"]: dense.search(index, q["question"], len(index["chunks"])) for q in all_questions}
    dense_q = {q["id"]: evaluate(dense_ranked[q["id"]], q, texts) for q in answerable}

    # 1. The ceiling: is the evidence anywhere in dense's top N? A reranker can only re-order what's there.
    print(f"ceiling: dense on {FOLDER}, metric cover, {len(ids)} answerable questions")
    print("".join(f"{'hit@' + str(k):>9}" for k in CEILING_KS) + f"{'hit@all':>9}")
    print("".join(f"{sum(1 for i in ids if is_hit(dense_q[i]['rank'], k)):>9}" for k in CEILING_KS)
          + f"{sum(1 for i in ids if dense_q[i]['rank'] is not None):>9}")
    print()
    if len(sys.argv) > 1 and sys.argv[1] == "ceiling":
        sys.exit(0)
    if N is None:
        sys.exit("set N in src/rerank_eval.py from your rule (run with 'ceiling' first)")

    # 2. The reranker. Load + one warm-up call are not timed (they happen once, not per question).
    started = time.perf_counter()
    model = rerank.load_reranker()
    print(f"loaded {rerank.MODEL_NAME} in {time.perf_counter() - started:.1f} s, shortlist N = {N}")
    rerank.rerank(model, "warm-up", dense_ranked[ids[0]][:1])

    rr_ranked, times_ms, top_score = {}, {}, {}
    for q in all_questions:
        started = time.perf_counter()
        rr_ranked[q["id"]] = reranked_list(model, q["question"], dense_ranked[q["id"]], N)
        times_ms[q["id"]] = (time.perf_counter() - started) * 1000
        top_score[q["id"]] = rr_ranked[q["id"]][0][1]
    rr_q = {q["id"]: evaluate(rr_ranked[q["id"]], q, texts) for q in answerable}

    # 3. Dense vs dense + rerank, at the budget.
    print(f"{'setting':<16}" + "".join(f"{'@' + str(k):>6}" for k in KS) + f"{'@' + format(BUDGET, ','):>9} {'avg n':>6}")
    summary_row("dense", dense_q, ids)
    summary_row(f"dense{N} + rerank", rr_q, ids)
    gained = sorted(i for i in ids if rr_q[i]["budget_hit"] and not dense_q[i]["budget_hit"])
    lost = sorted(i for i in ids if dense_q[i]["budget_hit"] and not rr_q[i]["budget_hit"])
    print(f"at the budget: gained {gained or '-'}   lost {lost or '-'}")
    print()

    # 4. Every question: dense rank / chunks that fit -> reranked rank / chunks that fit.
    print("per question: cover rank / chunks that fit the budget   (+ = hit at the budget, - = never covered)")
    print(f"{'id':<5} {'type':<11}{'dense':>10}{'reranked':>12}")
    for q in answerable:
        cells = ""
        for x in (dense_q[q["id"]], rr_q[q["id"]]):
            rank = "-" if x["rank"] is None else str(x["rank"])
            cells += f"{rank + '/' + str(x['n_budget']) + (' +' if x['budget_hit'] else ' .'):>11}"
        star = "   <-" if q["id"] in FOCUS else ""
        print(f"{q['id']:<5} {q['type']:<11}{cells}{star}")
    print()

    # 5. Time and the 512 limit.
    t = list(times_ms.values())
    print(f"rerank time per question (N = {N}): avg {sum(t) / len(t):.0f} ms, max {max(t):.0f} ms "
          f"(the answer call is ~1,500 ms; dense search < 1 ms)")
    pairs = [(q["question"], chunk) for q in all_questions for chunk, _s in dense_ranked[q["id"]][:N]]
    over = sum(1 for question, chunk in pairs if rerank.pair_tokens(model, question, chunk) > rerank.MAX_TOKENS)
    print(f"pairs over {rerank.MAX_TOKENS} tokens (question + file name + chunk): {over} of {len(pairs)}")
    print()

    # 6. Only look: is the top reranker score lower when nothing relevant exists? (Dense top scores, for comparison.)
    print("top score per question, highest first   (* = none question)")
    print(f"{'id':<5} {'type':<11}{'reranker':>9}{'dense':>8}")
    for q in sorted(all_questions, key=lambda x: -top_score[x["id"]]):
        mark = " *" if q["type"] == "none" else ""
        print(f"{q['id']:<5} {q['type']:<11}{top_score[q['id']]:>9.3f}{dense_ranked[q['id']][0][1]:>8.3f}{mark}")
