import os
import re
import sys
import json
import config
import corpus

# Overlap as a share of the chunk size: today's 200 / 1500 (13.3%). Keeping the RATIO fixed means
# only the size changes between settings, and 1500 gives back exactly today's overlap of 200.
OVERLAP_RATIO = 200 / 1500

# --- section-based chunking (python src/chunker.py sections) ---
SECTION_CAP = 2500   # a piece is never longer than this; long sections are cut at paragraph breaks
LAW_FILES = {"MVAct_ChII_licensing.txt": "MVAct", "CMVR_ChII_licensing.txt": "CMVR"}
# "9.      Grant of driving licence. - (1) ..."  or  "[8. Minimum educational qualification ..."
HEADING = re.compile(r"^[ \t]*\[?(\d{1,3})\.\s+([A-Z].*)$", re.M)
# Footnotes look like headings ("9. Sub-S. (1) substituted by Act 54 of 1994 ..."): their vocabulary gives them away.
AMENDMENT_NOTE = re.compile(r"w\.e\.f|G\.S\.R|Act \d+ of \d{4}|"
                            r"^(Ins|Subs|Substituted|Inserted|Omitted|Added|Item|Proviso|Clause|Rule|"
                            r"The word|Earlier|Sub-S|Sub-Cl)\b", re.I)
PARAGRAPH_BREAK = re.compile(r"\n[ \t]*\n")


def chunk_text(text, size, overlap):
    # Returns a list of (start, end) positions. Each chunk starts (size - overlap) after the previous one.
    if overlap >= size:
        raise ValueError(f"chunk_overlap ({overlap}) must be smaller than chunk_size ({size}), or the loop never moves")

    positions = []
    start = 0
    while True:
        end = min(start + size, len(text))
        positions.append((start, end))
        if end == len(text):
            break
        start += size - overlap
    return positions


def build_chunks(corpus_texts, size, overlap):
    # Each file is cut on its own, so a chunk never mixes two files.
    chunks = []
    for file_name, text in corpus_texts.items():
        for i, (start, end) in enumerate(chunk_text(text, size, overlap)):
            chunks.append({
                "chunk_id": f"{file_name}#{i}",
                "source_file": file_name,
                "start": start,
                "end": end,
                "text": text[start:end],
            })
    return chunks


def law_units(text, name):
    # [(start, end, label)] one per Section/Rule. A heading counts only if it is not an amendment note
    # AND its number is exactly the previous heading's + 1 (that skips list items like "4. Passport,").
    starts = []
    expected = None
    for m in HEADING.finditer(text):
        number = int(m.group(1))
        if AMENDMENT_NOTE.search(m.group(2)):
            continue
        if expected is None or number == expected:
            starts.append((m.start(), f"{name} {number}", m.group(2).strip()[:45]))
            expected = number + 1

    units = []
    if starts and starts[0][0] > 0:
        units.append((0, starts[0][0], f"{name} preamble"))   # the chapter title before the first heading
    for i, (start, label, _title) in enumerate(starts):
        end = starts[i + 1][0] if i + 1 < len(starts) else len(text)
        units.append((start, end, label))
    return units, starts


def faq_units(text):
    # [(start, end, "FAQ")] one per question: a line starting with "Q." or ending with "?" opens a new piece.
    starts = [0]
    pos = 0
    for line in text.splitlines(keepends=True):
        stripped = line.strip()
        if pos > 0 and (stripped.startswith("Q.") or stripped.endswith("?")):
            starts.append(pos)
        pos += len(line)
    ends = starts[1:] + [len(text)]
    return [(s, e, "FAQ") for s, e in zip(starts, ends)]


def cap_pieces(text, start, end, cap):
    # Cut [start, end) into pieces of at most `cap` characters, at paragraph breaks where possible.
    breaks = [start + m.end() for m in PARAGRAPH_BREAK.finditer(text[start:end])]
    pieces = []
    current = start
    while end - current > cap:
        fits = [b for b in breaks if current < b <= current + cap]
        cut = fits[-1] if fits else current + cap   # the last break that fits; hard cut only if none does
        pieces.append((current, cut))
        current = cut
    pieces.append((current, end))
    return pieces


def build_section_chunks(corpus_texts, cap=SECTION_CAP):
    # Like build_chunks, but cut where the document itself starts a new unit. start/end stay real file positions.
    chunks = []
    headings = {}
    for file_name, text in corpus_texts.items():
        if file_name in LAW_FILES:
            units, headings[file_name] = law_units(text, LAW_FILES[file_name])
        else:
            units = faq_units(text)
        i = 0
        for unit_start, unit_end, label in units:
            for start, end in cap_pieces(text, unit_start, unit_end, cap):
                if not text[start:end].strip():
                    continue   # a whitespace-only piece holds nothing to find
                chunks.append({
                    "chunk_id": f"{file_name}#{i}",
                    "source_file": file_name,
                    "start": start,
                    "end": end,
                    "text": text[start:end],
                    "section": label,
                })
                i += 1
    return chunks, headings


def load_chunks(index_dir):
    # Used by bm25.py and the experiments: read the saved chunks back.
    with open(os.path.join(index_dir, "chunks.jsonl"), encoding="utf-8") as f:
        return [json.loads(line) for line in f]


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    settings = config.load_config()
    corpus_texts = corpus.load_corpus(settings["corpus_dir"])
    sections = len(sys.argv) > 1 and sys.argv[1] == "sections"

    if sections:
        # python src/chunker.py sections  ->  one piece per Section / Rule / FAQ question, saved in index/sections/
        size, overlap = SECTION_CAP, 0
        out_dir = os.path.join(settings["index_dir"], "sections")
        chunks, headings = build_section_chunks(corpus_texts)
    elif len(sys.argv) > 1:
        # python src/chunker.py 500  ->  size 500, overlap 67, saved in index/c500/
        size = int(sys.argv[1])
        overlap = round(size * OVERLAP_RATIO)
        out_dir = os.path.join(settings["index_dir"], f"c{size}")
        chunks = build_chunks(corpus_texts, size, overlap)
    else:
        # python src/chunker.py      ->  exactly as before: the config's size and overlap, saved in index/
        size = settings["chunk_size"]
        overlap = settings["chunk_overlap"]
        out_dir = settings["index_dir"]
        chunks = build_chunks(corpus_texts, size, overlap)

    # Rebuilt from data/processed every time, so "w" is safe here.
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "chunks.jsonl")
    with open(out_path, "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    if sections:
        print(f"sections: cut at Section / Rule / question starts, pieces capped at {SECTION_CAP} chars, no overlap")
        for file_name, found in headings.items():
            numbers = [int(label.split()[1]) for _, label, _ in found]
            gaps = [n for n in range(numbers[0], numbers[-1] + 1) if n not in numbers]
            print(f"\n{file_name}: {len(found)} headings, {numbers[0]} to {numbers[-1]}, missing: {gaps or 'none'}")
            for _, label, title in found:
                print(f"   {label:<9} {title}")
    else:
        print(f"chunk_size {size}, overlap {overlap}, step {size - overlap}")
    print()
    print(f"{'FILE':<50} {'CHUNKS':>6} {'min':>6} {'avg':>6} {'max':>6}")
    for file_name in corpus_texts:
        lengths = [len(c["text"]) for c in chunks if c["source_file"] == file_name]
        print(f"{file_name:<50} {len(lengths):>6} {min(lengths):>6} {sum(lengths) // len(lengths):>6} {max(lengths):>6}")
    print(f"{'TOTAL':<50} {len(chunks):>6}")
    print()
    print("saved:", out_path)

    # Built-in check: a new folder with today's size must hold exactly today's chunks.
    base_path = os.path.join(settings["index_dir"], "chunks.jsonl")
    if not sections and out_dir != settings["index_dir"] and size == settings["chunk_size"] and os.path.exists(base_path):
        same = load_chunks(out_dir) == load_chunks(settings["index_dir"])
        print(f"{out_dir} vs {settings['index_dir']}/: {'identical' if same else 'DIFFERENT'} ({len(chunks)} chunks)")

    # Look at one chunk: this is what BM25 will search and the model will read.
    # CMVR#33 holds the whole q03 rule (Form 11, sixty days), thanks to the overlap.
    by_id = {c["chunk_id"]: c for c in chunks}
    sample = by_id.get("CMVR_ChII_licensing.txt#33", chunks[0])
    print()
    print(f"--- sample: {sample['chunk_id']}  (chars {sample['start']}-{sample['end']}) ---")
    print(sample["text"])
    print("--- end of sample ---")
