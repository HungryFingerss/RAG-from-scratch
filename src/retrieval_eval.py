import sys
import config
import corpus
import chunker
import questions
import bm25
import dense
import hybrid

KS = [1, 3, 5]
TYPES = ["exact", "paraphrase", "multi"]
LAW_FILES = ["CMVR_ChII_licensing.txt", "MVAct_ChII_licensing.txt"]


def evidence_span(texts, file_name, evidence):
    # Where the evidence sits in its file, as (start, end) character positions.
    start = texts[file_name].find(evidence)
    if start == -1:
        # A broken question must stop the run, never quietly count as a miss.
        raise ValueError(f"evidence not found in {file_name}: {evidence[:60]!r}")
    return start, start + len(evidence)


def overlaps(chunk, file_name, span):
    # The one definition of "this chunk holds (part of) the evidence": same file, and the ranges overlap.
    # Used here for retrieval hits and by citations.py for "cites the evidence".
    ev_start, ev_end = span
    return chunk["source_file"] == file_name and chunk["start"] < ev_end and ev_start < chunk["end"]


def first_hit_rank(ranked_chunks, file_name, span):
    # OLD metric ("touch"): rank (1 = best) of the first chunk from the same file that overlaps the evidence at all.
    # Kept only to show how much the new metric changes things.
    for rank, (chunk, _score) in enumerate(ranked_chunks, start=1):   # _ = not used here
        if overlaps(chunk, file_name, span):
            return rank
    return None   # not in the list: possible for hybrid, which only ranks its pool (top 20 of each search)


def covering_rank(ranked_chunks, file_name, span, text):
    # NEW metric ("cover"): the rank at which the chunks so far TOGETHER contain every non-space
    # character of the evidence. A chunk that only touches the first line of a rule is not enough.
    ev_start, ev_end = span
    missing = {i for i in range(ev_start, ev_end) if not text[i].isspace()}
    for rank, (chunk, _score) in enumerate(ranked_chunks, start=1):
        if chunk["source_file"] == file_name:
            missing -= set(range(chunk["start"], chunk["end"]))
            if not missing:
                return rank
    return None   # never fully covered by the ranked list: a miss


def question_rank(search, index, q, texts, metric="cover"):
    # search is a function: bm25.search, dense.search or hybrid.search (same inputs, same output).
    # Rank every chunk once; the question's rank is where its evidence is found (metric "cover" or old "touch").
    # Multi questions need both passages, so their rank is the later of the two.
    # None = the evidence is never found in the list, which counts as a miss.
    ranked = search(index, q["question"], len(index["chunks"]))
    return evidence_rank(ranked, q, texts, metric)


def evidence_rank(ranked, q, texts, metric="cover"):
    # The same rule as question_rank, for a ranked list you already have (chunk_eval.py reuses it).
    def passage_rank(file_name, evidence):
        span = evidence_span(texts, file_name, evidence)
        if metric == "touch":
            return first_hit_rank(ranked, file_name, span)
        return covering_rank(ranked, file_name, span, texts[file_name])

    rank = passage_rank(q["source_file"], q["evidence"])
    if q["type"] == "multi":
        rank_2 = passage_rank(q["source_file_2"], q["evidence_2"])
        rank = None if rank is None or rank_2 is None else max(rank, rank_2)
    return rank


def law_share(search, index, question_list, k):
    # Of all top-k slots over these questions, how many hold a law chunk (CMVR / MVAct)?
    law = 0
    total = 0
    for q in question_list:
        for chunk, _score in search(index, q["question"], k):
            total += 1
            if chunk["source_file"] in LAW_FILES:
                law += 1
    return law, total


def is_hit(r, k):
    return r is not None and r <= k


def hit_cell(ranks, k):
    hits = sum(1 for r in ranks if is_hit(r, k))
    return f"{hits}/{len(ranks)} ({hits * 100 // len(ranks)}%)"


def print_table(name, answerable, ranks):
    print(f"=== {name} ===")
    print(f"{'type':<12} {'n':>3}" + "".join(f"{'hit@' + str(k):>14}" for k in KS))
    for t in TYPES + ["all"]:
        group = [ranks[q["id"]] for q in answerable if t == "all" or q["type"] == t]
        print(f"{t:<12} {len(group):>3}" + "".join(f"{hit_cell(group, k):>14}" for k in KS))
    print()


def rank_cell(r):
    if r is None:
        return "- miss"
    return f"{r}" if r <= max(KS) else f"{r} miss"


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    settings = config.load_config()
    top_k = settings["retrieval_top_k"]
    tokenizer_name = settings["retrieval_tokenizer"]

    texts = corpus.load_corpus(settings["corpus_dir"])
    chunks = chunker.load_chunks(settings["index_dir"])
    all_questions = questions.load_questions(settings["questions_file"])
    answerable = [q for q in all_questions if q["type"] != "none"]

    # name -> (search function, index). Each index is built once, then used for every question.
    # Hybrid is made from the SAME two indexes, so all three methods share them.
    bm25_index = bm25.build_index(chunks, bm25.TOKENIZERS[tokenizer_name])
    dense_index = dense.load_index(settings["index_dir"])
    methods = {
        f"bm25 ({tokenizer_name})": (bm25.search, bm25_index),
        "dense": (dense.search, dense_index),
        "hybrid": (hybrid.search, hybrid.combine(chunks, bm25_index, dense_index)),
    }
    names = list(methods)

    print(f"{len(chunks)} chunks, {len(answerable)} answerable questions")
    print("a question is a hit at k if the top k chunks TOGETHER contain all of its evidence (metric: cover)")
    print("(multi: both evidence passages must be in the top k)")
    print()

    # The metric change, made visible: old "touch" vs new "cover" at k=top_k, per method.
    print(f"metric check at k={top_k}: touch (old) vs cover (new)")
    for name, (search, index) in methods.items():
        touch = {q["id"]: question_rank(search, index, q, texts, metric="touch") for q in answerable}
        cover = {q["id"]: question_rank(search, index, q, texts) for q in answerable}
        t_hits = {i for i, r in touch.items() if is_hit(r, top_k)}
        c_hits = {i for i, r in cover.items() if is_hit(r, top_k)}
        print(f"  {name:<22} touch {len(t_hits):>2}/{len(answerable)}   cover {len(c_hits):>2}/{len(answerable)}"
              f"   lost by the stricter rule: {sorted(t_hits - c_hits) or 'none'}")
    print()

    # (a) hit@k by type, one table per method.
    # ranks[method name][question id] = rank of the evidence
    ranks = {}
    for name, (search, index) in methods.items():
        ranks[name] = {q["id"]: question_rank(search, index, q, texts) for q in answerable}
        print_table(name, answerable, ranks[name])

    # (b) one line per question: how far down was the evidence, for each method?
    print(f"{'id':<5} {'type':<11}" + "".join(f"{n:>23}" for n in names))
    for q in answerable:
        cells = "".join(f"{rank_cell(ranks[n][q['id']]):>23}" for n in names)
        print(f"{q['id']:<5} {q['type']:<11}{cells}")
    print()

    # Who found what (hit = rank <= top_k, the k the RAG runs use).
    a, b, h = names
    found = {n: {q["id"] for q in answerable if is_hit(ranks[n][q["id"]], top_k)} for n in names}
    print(f"hits at k={top_k}, bm25 vs dense:")
    print(f"  both:              {sorted(found[a] & found[b])}")
    print(f"  only {a}: {sorted(found[a] - found[b])}")
    print(f"  only {b}:            {sorted(found[b] - found[a])}")
    print(f"  neither:           {sorted({q['id'] for q in answerable} - found[a] - found[b])}")
    print()

    # What merging cost and what it bought.
    print(f"hybrid vs the two alone, at k={top_k}:")
    print(f"  hybrid lost   (bm25 or dense found it, hybrid didn't): {sorted((found[a] | found[b]) - found[h])}")
    print(f"  hybrid gained (neither alone found it, hybrid did):    {sorted(found[h] - found[a] - found[b])}")
    print()

    # (c) law share of the retrieved slots, over all questions (same as the exp2 number).
    law_chunks = sum(1 for c in chunks if c["source_file"] in LAW_FILES)
    print(f"law share (CMVR + MVAct), top {top_k} of all {len(all_questions)} questions:")
    print(f"  {'whole corpus':<22} {law_chunks}/{len(chunks)} chunks ({law_chunks * 100 // len(chunks)}%)")
    for name, (search, index) in methods.items():
        law, total = law_share(search, index, all_questions, top_k)
        print(f"  {name:<22} {law}/{total} slots ({law * 100 // total}%)")
