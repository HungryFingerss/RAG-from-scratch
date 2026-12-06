import os
import sys
import json
import config
import corpus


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


def load_chunks(index_dir):
    # Used by bm25.py and the experiments: read the saved chunks back.
    with open(os.path.join(index_dir, "chunks.jsonl"), encoding="utf-8") as f:
        return [json.loads(line) for line in f]


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    settings = config.load_config()
    size = settings["chunk_size"]
    overlap = settings["chunk_overlap"]

    corpus_texts = corpus.load_corpus(settings["corpus_dir"])
    chunks = build_chunks(corpus_texts, size, overlap)

    # Rebuilt from data/processed every time, so "w" is safe here.
    os.makedirs(settings["index_dir"], exist_ok=True)
    out_path = os.path.join(settings["index_dir"], "chunks.jsonl")
    with open(out_path, "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    print(f"chunk_size {size}, overlap {overlap}, step {size - overlap}")
    print()
    print(f"{'FILE':<50} {'CHUNKS':>6}")
    for file_name in corpus_texts:
        count = sum(1 for c in chunks if c["source_file"] == file_name)
        print(f"{file_name:<50} {count:>6}")
    print(f"{'TOTAL':<50} {len(chunks):>6}")
    print()
    print("saved:", out_path)

    # Look at one chunk: this is what BM25 will search and the model will read.
    # CMVR#33 holds the whole q03 rule (Form 11, sixty days), thanks to the overlap.
    by_id = {c["chunk_id"]: c for c in chunks}
    sample = by_id.get("CMVR_ChII_licensing.txt#33", chunks[0])
    print()
    print(f"--- sample: {sample['chunk_id']}  (chars {sample['start']}-{sample['end']}) ---")
    print(sample["text"])
    print("--- end of sample ---")
