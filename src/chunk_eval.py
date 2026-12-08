import os
import sys
import json
import config
import corpus
import questions
import dense
from retrieval_eval import evidence_rank, is_hit, TYPES

SETTINGS = ["c500", "c1000", "c1500", "c2500", "sections"]   # folders under index/
KS = [1, 3, 5, 10]
BUDGET = 7500       # characters of chunk text per prompt: today's 5 x 1,500
FOCUS = ["q05", "q06", "q07", "q12", "q22", "q32"]   # near misses + the two chunking cases


def budget_count(ranked, budget):
    # How many top chunks fit in the budget: keep adding while the total stays <= budget.
    total = 0
    n = 0
    for chunk, _score in ranked:
        if total + len(chunk["text"]) > budget:
            break
        total += len(chunk["text"])
        n += 1
    return n, total


def evaluate_setting(folder, answerable, texts):
    # Dense search over one chunk setting. Per question: cover rank, how many chunks fit the budget, hit or not.
    index = dense.load_index(folder)
    with open(os.path.join(folder, "embeddings_meta.json"), encoding="utf-8") as f:
        over_limit = json.load(f)["chunks_over_limit"]

    per_q = {}
    for q in answerable:
        ranked = dense.search(index, q["question"], len(index["chunks"]))
        rank = evidence_rank(ranked, q, texts)            # metric: cover
        n, chars = budget_count(ranked, BUDGET)
        per_q[q["id"]] = {"rank": rank, "n_budget": n, "chars": chars, "budget_hit": is_hit(rank, n)}
    return {"chunks": len(index["chunks"]), "over_limit": over_limit, "per_q": per_q}


def count(per_q, ids, test):
    return sum(1 for i in ids if test(per_q[i]))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    settings = config.load_config()
    texts = corpus.load_corpus(settings["corpus_dir"])
    answerable = [q for q in questions.load_questions(settings["questions_file"]) if q["type"] != "none"]
    ids = [q["id"] for q in answerable]

    results = {}
    for name in SETTINGS:
        results[name] = evaluate_setting(os.path.join(settings["index_dir"], name), answerable, texts)

    # 1. Summary: hit@k (not fair across sizes) and hit at the equal budget (fair).
    print(f"dense, metric: cover, {len(ids)} answerable questions")
    print(f"hit @ {BUDGET:,} = the top chunks that fit in {BUDGET:,} characters together contain all the evidence")
    print()
    header = f"{'setting':<9} {'chunks':>6} {'>512':>5}" + "".join(f"{'@' + str(k):>6}" for k in KS)
    print(header + f"{'@' + format(BUDGET, ','):>9} {'avg n':>6} {'avg chars':>10}")
    for name, r in results.items():
        p = r["per_q"]
        cells = "".join(f"{count(p, ids, lambda x, k=k: is_hit(x['rank'], k)):>6}" for k in KS)
        avg_n = sum(p[i]["n_budget"] for i in ids) / len(ids)
        avg_chars = sum(p[i]["chars"] for i in ids) // len(ids)
        print(f"{name:<9} {r['chunks']:>6} {r['over_limit']:>5}{cells}"
              f"{count(p, ids, lambda x: x['budget_hit']):>9} {avg_n:>6.1f} {avg_chars:>10,}")
    print()

    # 2. The fair number, by question type.
    print(f"hit @ {BUDGET:,} by type")
    print(f"{'setting':<9}" + "".join(f"{t + ' (' + str(sum(1 for q in answerable if q['type'] == t)) + ')':>16}" for t in TYPES))
    for name, r in results.items():
        cells = ""
        for t in TYPES:
            group = [q["id"] for q in answerable if q["type"] == t]
            cells += f"{count(r['per_q'], group, lambda x: x['budget_hit']):>16}"
        print(f"{name:<9}{cells}")
    print()

    # 3. Gained / lost against today's setting (c1500), at the budget.
    base = {i for i in ids if results["c1500"]["per_q"][i]["budget_hit"]}
    print(f"at the budget, compared with c1500 (today):")
    for name, r in results.items():
        if name == "c1500":
            continue
        now = {i for i in ids if r["per_q"][i]["budget_hit"]}
        print(f"  {name:<9} gained {sorted(now - base) or '-'}   lost {sorted(base - now) or '-'}")
    print()

    # 4. Every question: cover rank / chunks that fit the budget, and hit (+) or miss (.).
    print("per question: cover rank / chunks that fit the budget   (+ = hit at the budget, - = never covered)")
    print(f"{'id':<5} {'type':<11}" + "".join(f"{n:>12}" for n in SETTINGS))
    for q in answerable:
        cells = ""
        for name in SETTINGS:
            x = results[name]["per_q"][q["id"]]
            rank = "-" if x["rank"] is None else str(x["rank"])
            cells += f"{rank + '/' + str(x['n_budget']) + (' +' if x['budget_hit'] else ' .'):>12}"
        star = "   <-" if q["id"] in FOCUS else ""
        print(f"{q['id']:<5} {q['type']:<11}{cells}{star}")
