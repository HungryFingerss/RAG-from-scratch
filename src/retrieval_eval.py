import sys
import config
import corpus
import chunker
import questions
import bm25

KS = [1, 3, 5]
TOKENIZERS = bm25.TOKENIZERS   # one list of tokenizers, kept next to them in bm25.py
TYPES = ["exact", "paraphrase", "multi"]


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


def question_rank(index, q, texts):
    # Rank every chunk once; the question's rank is where its evidence first shows up.
    # Multi questions need both passages, so their rank is the later of the two.
    ranked = bm25.search(index, q["question"], len(index["chunks"]))

    rank = first_hit_rank(ranked, q["source_file"], evidence_span(texts, q["source_file"], q["evidence"]))
    if q["type"] == "multi":
        span_2 = evidence_span(texts, q["source_file_2"], q["evidence_2"])
        rank_2 = first_hit_rank(ranked, q["source_file_2"], span_2)
        rank = max(rank, rank_2)
    return rank


def hit_cell(ranks, k):
    hits = sum(1 for r in ranks if r <= k)
    return f"{hits}/{len(ranks)} ({hits * 100 // len(ranks)}%)"


def print_table(name, answerable, ranks):
    print(f"=== tokenizer: {name} ===")
    print(f"{'type':<12} {'n':>3}" + "".join(f"{'hit@' + str(k):>14}" for k in KS))
    for t in TYPES + ["all"]:
        group = [ranks[q["id"]] for q in answerable if t == "all" or q["type"] == t]
        print(f"{t:<12} {len(group):>3}" + "".join(f"{hit_cell(group, k):>14}" for k in KS))
    print()


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    settings = config.load_config()

    texts = corpus.load_corpus(settings["corpus_dir"])
    chunks = chunker.load_chunks(settings["index_dir"])
    all_questions = questions.load_questions(settings["questions_file"])
    answerable = [q for q in all_questions if q["type"] != "none"]

    print(f"{len(chunks)} chunks, {len(answerable)} answerable questions")
    print("a question is a hit at k if a chunk overlapping its evidence is in the top k")
    print("(multi: both evidence passages must be in the top k)")
    print()

    # ranks[tokenizer name][question id] = rank of the evidence
    ranks = {}
    for name, tokenizer in TOKENIZERS.items():
        index = bm25.build_index(chunks, tokenizer)
        ranks[name] = {q["id"]: question_rank(index, q, texts) for q in answerable}
        print_table(name, answerable, ranks[name])

    # One line per question: how far down was the evidence, for each tokenizer?
    names = list(TOKENIZERS)
    print(f"{'id':<5} {'type':<11}" + "".join(f"{n:>16}" for n in names))
    for q in answerable:
        cells = ""
        for n in names:
            r = ranks[n][q["id"]]
            mark = "" if r <= max(KS) else "  miss"
            cells += f"{str(r) + mark:>16}"
        print(f"{q['id']:<5} {q['type']:<11}{cells}")
