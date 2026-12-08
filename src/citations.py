import os
import re
import sys
import json
import config
import corpus
import chunker
import questions
from retrieval_eval import evidence_span, overlaps

# A citation is [2], [1, 3] (what the prompt asks for) or 【2】 / 【2†L1-L4】 (gpt-oss's own style).
# Both are counted as citations; the format is reported separately.
CITE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]|【(\d+)(?:†[^】]*)?】")
# Only citation markers (and spaces / punctuation): a piece like "[4]" left over after a split.
ONLY_CITES = re.compile(r"^(?:\s*(?:\[\d+(?:\s*,\s*\d+)*\]|【\d+(?:†[^】]*)?】)[\s.,;]*)+$")
# Don't end a sentence after these (e.g. "Rs. 150", "S. 7", "No. 4").
ABBREVIATIONS = ("Rs.", "No.", "S.", "St.", "Dr.", "Mr.", "e.g.", "i.e.", "viz.", "etc.", "Sub-S.", "sub-S.")
BULLET = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+")
MIN_WORDS = 4   # shorter pieces are not counted as fact sentences


def cited_numbers(text):
    # All document numbers cited in a piece of text, e.g. "fee [2] and age 【4†L1】" -> [2, 4]
    numbers = []
    for square, odd in CITE.findall(text):
        for n in (square or odd).split(","):
            numbers.append(int(n))
    return numbers


def citation_format(answer):
    square = bool(re.search(r"\[\d", answer))
    odd = "【" in answer
    if square and odd:
        return "mixed"
    if odd:
        return "【】"
    return "[n]" if square else "none"


def is_heading(line):
    # "**Where to apply**", "## Fees", "Documents needed:" are labels, not claims.
    bare = CITE.sub("", line).strip()
    return bare.startswith("#") or bare.endswith(":") or (bare.startswith("**") and bare.endswith("**"))


def split_sentences(answer):
    # Answer -> [{"text", "cites", "fact"}]. Lines first (bullets, paragraphs), then sentence ends.
    sentences = []
    for line in answer.split("\n"):
        line = BULLET.sub("", line).strip()
        if not line or set(line) <= set("|-: "):   # empty, or a table separator row
            continue
        if is_heading(line):
            sentences.append({"text": line, "cites": cited_numbers(line), "fact": False})
            continue

        pieces = []
        for piece in re.split(r"(?<=[.!?])\s+", line):
            if pieces and ONLY_CITES.match(piece):
                pieces[-1] += " " + piece        # "...years. [4]": the [4] belongs to the sentence before
            elif pieces and pieces[-1].endswith(ABBREVIATIONS):
                pieces[-1] += " " + piece        # "Rs. 150" is one sentence, not two
            else:
                pieces.append(piece)

        for piece in pieces:
            words = CITE.sub("", piece).split()
            sentences.append({"text": piece, "cites": cited_numbers(piece), "fact": len(words) >= MIN_WORDS})
    return sentences


def evidence_spans(texts, q):
    # [(file, span)] for the evidence passages: 1, or 2 for most multi questions.
    spans = [(q["source_file"], evidence_span(texts, q["source_file"], q["evidence"]))]
    if q["type"] == "multi" and q["evidence_2"].strip():
        spans.append((q["source_file_2"], evidence_span(texts, q["source_file_2"], q["evidence_2"])))
    return spans


def covers_all(chunks, spans):
    # True if every evidence passage overlaps at least one of these chunks.
    return all(any(overlaps(c, f, span) for c in chunks) for f, span in spans)


def check_answer(q, answer, given_chunks, texts):
    # The three checks for one answered question. given_chunks[0] is document [1], and so on.
    sentences = split_sentences(answer)
    all_cites = [n for s in sentences for n in s["cites"]]
    facts = [s for s in sentences if s["fact"]]
    result = {
        "format": citation_format(answer),
        "sentences": sentences,
        "fact_sentences": len(facts),
        "cited_fact_sentences": sum(1 for s in facts if s["cites"]),
        # (a) a citation outside 1..k points at a document that doesn't exist
        "invalid": [n for n in all_cites if not 1 <= n <= len(given_chunks)],
        "evidence_retrieved": None,
        "cites_evidence": None,
    }
    if q["type"] != "none":
        # (c) only meaningful if the evidence was among the given chunks: you can't cite what you weren't given
        spans = evidence_spans(texts, q)
        cited_chunks = [given_chunks[n - 1] for n in set(all_cites) if 1 <= n <= len(given_chunks)]
        result["evidence_retrieved"] = covers_all(given_chunks, spans)
        result["cites_evidence"] = covers_all(cited_chunks, spans)
    return result


def run_chunks(retrieval, default_dir):
    # The chunks this run actually used. exp5+ record their index folder in retrieval.jsonl;
    # older runs didn't, and used the default index/. Looking ids up in the WRONG folder would give
    # different text with no error ("#12" is a different piece in index/sections than in index/).
    dirs = {row.get("index_dir", default_dir) for row in retrieval.values()}
    if len(dirs) != 1:
        raise ValueError(f"one run, several index folders: {dirs}")
    index_dir = dirs.pop()
    return index_dir, {c["chunk_id"]: c for c in chunker.load_chunks(index_dir)}


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return {row["question_id"]: row for row in map(json.loads, f)}


def pct(a, b):
    return f"{a}/{b} ({a * 100 // b}%)" if b else "0/0"


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    run_dir = sys.argv[1]
    show = sys.argv[2] if len(sys.argv) > 2 else None   # optional: a question id, to print its sentences
    settings = config.load_config()

    texts = corpus.load_corpus(settings["corpus_dir"])
    golden = {q["id"]: q for q in questions.load_questions(settings["questions_file"])}
    traces = load_jsonl(os.path.join(run_dir, "traces.jsonl"))
    grades = load_jsonl(os.path.join(run_dir, "grades_judge_v2.jsonl"))
    retrieval = load_jsonl(os.path.join(run_dir, "retrieval.jsonl"))
    index_dir, chunk_by_id = run_chunks(retrieval, settings["index_dir"])

    rows = []
    for qid, t in traces.items():
        g = grades[qid]
        if g["refused"] or g["has_error"] or g["is_empty"]:
            continue   # nothing to cite
        given = [chunk_by_id[c["chunk_id"]] for c in retrieval[qid]["chunks"]]
        r = check_answer(golden[qid], t["answer"], given, texts)
        r.update({"question_id": qid, "type": t["type"], "verdict": g["verdict"]})
        rows.append(r)

    out_path = os.path.join(run_dir, "citations.jsonl")
    with open(out_path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"{len(rows)} answered questions (refusals skipped), chunks from {index_dir}\n")
    print(f"{'id':<5} {'type':<11} {'verdict':<8} {'format':<7} {'cited/facts':>11} {'invalid':>8}  evidence")
    for r in rows:
        if r["evidence_retrieved"] is None:
            ev = "-"
        elif not r["evidence_retrieved"]:
            ev = "not retrieved"
        else:
            ev = "cited" if r["cites_evidence"] else "retrieved, NOT cited"
        cov = f"{r['cited_fact_sentences']}/{r['fact_sentences']}"
        print(f"{r['question_id']:<5} {r['type']:<11} {str(r['verdict']):<8} {r['format']:<7} {cov:>11} "
              f"{len(r['invalid']):>8}  {ev}")

    n_cites = sum(len(s["cites"]) for r in rows for s in r["sentences"])
    n_invalid = sum(len(r["invalid"]) for r in rows)
    facts = sum(r["fact_sentences"] for r in rows)
    cited = sum(r["cited_fact_sentences"] for r in rows)
    retrieved = [r for r in rows if r["evidence_retrieved"]]
    formats = {}
    for r in rows:
        formats[r["format"]] = formats.get(r["format"], 0) + 1

    print()
    print(f"(a) valid citations:               {pct(n_cites - n_invalid, n_cites)}")
    print(f"(b) fact sentences with a citation: {pct(cited, facts)}")
    print(f"    answers fully cited:           {pct(sum(1 for r in rows if r['cited_fact_sentences'] == r['fact_sentences']), len(rows))}")
    print(f"(c) cites the evidence chunk:      {pct(sum(1 for r in retrieved if r['cites_evidence']), len(retrieved))}"
          f"  (of answered questions whose evidence was in the prompt)")
    print(f"format: {formats}")
    print("saved:", out_path)

    if show:
        r = next(r for r in rows if r["question_id"] == show)
        print(f"\n{show} split into sentences:")
        for s in r["sentences"]:
            print(f"  {'FACT' if s['fact'] else '    '}  cites {s['cites']!s:<8} {s['text']}")
