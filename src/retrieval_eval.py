import sys
import config
import corpus
import chunker
import questions
import bm25
import dense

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


def first_hit_rank(ranked_chunks, file_name, span):
    # Rank (1 = best) of the first chunk from the same file that overlaps the evidence.
    ev_start, ev_end = span
    for rank, (chunk, _score) in enumerate(ranked_chunks, start=1):   # _ = not used here
        if chunk["source_file"] != file_name:
            continue
        if chunk["start"] < ev_end and ev_start < chunk["end"]:
            return rank
    return None   # cannot happen with a valid span: some chunk always covers it


def question_rank(search, index, q, texts):
    # search is a function: bm25.search or dense.search (same inputs, same output).
    # Rank every chunk once; the question's rank is where its evidence first shows up.
    # Multi questions need both passages, so their rank is the later of the two.
    ranked = search(index, q["question"], len(index["chunks"]))

    rank = first_hit_rank(ranked, q["source_file"], evidence_span(texts, q["source_file"], q["evidence"]))
    if q["type"] == "multi":
        span_2 = evidence_span(texts, q["source_file_2"], q["evidence_2"])
        rank_2 = first_hit_rank(ranked, q["source_file_2"], span_2)
        rank = max(rank, rank_2)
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


def hit_cell(ranks, k):
    hits = sum(1 for r in ranks if r <= k)
    return f"{hits}/{len(ranks)} ({hits * 100 // len(ranks)}%)"


def print_table(name, answerable, ranks):
    print(f"=== {name} ===")
    print(f"{'type':<12} {'n':>3}" + "".join(f"{'hit@' + str(k):>14}" for k in KS))
    for t in TYPES + ["all"]:
        group = [ranks[q["id"]] for q in answerable if t == "all" or q["type"] == t]
        print(f"{t:<12} {len(group):>3}" + "".join(f"{hit_cell(group, k):>14}" for k in KS))
    print()


def rank_cell(r):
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

    # name -> (search function, index). Both are built once, then used for every question.
    methods = {
        f"bm25 ({tokenizer_name})": (bm25.search, bm25.build_index(chunks, bm25.TOKENIZERS[tokenizer_name])),
        "dense": (dense.search, dense.load_index(settings["index_dir"])),
    }
    names = list(methods)

    print(f"{len(chunks)} chunks, {len(answerable)} answerable questions")
    print("a question is a hit at k if a chunk overlapping its evidence is in the top k")
    print("(multi: both evidence passages must be in the top k)")
    print()

    # (a) hit@k by type, one table per method.
    # ranks[method name][question id] = rank of the evidence
    ranks = {}
    for name, (search, index) in methods.items():
        ranks[name] = {q["id"]: question_rank(search, index, q, texts) for q in answerable}
        print_table(name, answerable, ranks[name])

    # (b) one line per question: how far down was the evidence, for each method?
    print(f"{'id':<5} {'type':<11}" + "".join(f"{n:>16}" for n in names))
    for q in answerable:
        cells = "".join(f"{rank_cell(ranks[n][q['id']]):>16}" for n in names)
        print(f"{q['id']:<5} {q['type']:<11}{cells}")
    print()

    # Who found what (hit = rank <= top_k, the k the RAG runs use).
    a, b = names
    found = {n: {q["id"] for q in answerable if ranks[n][q["id"]] <= top_k} for n in names}
    print(f"hits at k={top_k}:")
    print(f"  both:              {sorted(found[a] & found[b])}")
    print(f"  only {a}: {sorted(found[a] - found[b])}")
    print(f"  only {b}:            {sorted(found[b] - found[a])}")
    print(f"  neither:           {sorted({q['id'] for q in answerable} - found[a] - found[b])}")
    print()

    # (c) law share of the retrieved slots, over all questions (same as the exp2 number).
    law_chunks = sum(1 for c in chunks if c["source_file"] in LAW_FILES)
    print(f"law share (CMVR + MVAct), top {top_k} of all {len(all_questions)} questions:")
    print(f"  {'whole corpus':<16} {law_chunks}/{len(chunks)} chunks ({law_chunks * 100 // len(chunks)}%)")
    for name, (search, index) in methods.items():
        law, total = law_share(search, index, all_questions, top_k)
        print(f"  {name:<16} {law}/{total} slots ({law * 100 // total}%)")
