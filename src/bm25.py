import re
from collections import Counter
import sys
import config, chunker
import math
from rank_bm25 import BM25Okapi
import questions


ln = math.log

#  idf     = ln( (N − df + 0.5) / (df + 0.5) )
#  tf_part = tf × (k1+1) / ( tf + k1 × (1 − b + b × len / avg_len) )

K1 = 1.5
B = 0.75

def tokenize(text):
    lower_text = text.lower()
    tokens = re.findall(r"[a-z0-9]+", lower_text)
    return tokens

def tokenize_split(text):
    lower_text = text.lower()
    tokens = lower_text.split()
    return tokens

TOKENIZERS = {"tokenize": tokenize, "tokenize_split": tokenize_split}

def build_index(chunks, tokenizer=tokenize):
    lengths = []
    tfs = []
    df = Counter()

    for chunk in chunks:
        words = tokenizer(chunk["text"])
        lengths.append(len(words))
        tfs.append(Counter(words))
        df.update(set(words))

    avg_length = sum(lengths) / len(lengths)

    total_chunks = len(lengths)
    idf = {}

    for word, n in df.items():
        idf[word] = ln((total_chunks - n + 0.5) / (n + 0.5))

    avg_idf = sum(idf.values()) / len(idf.values())
    floor = 0.25 * avg_idf

    for word in idf:
        if idf[word] < 0:
            idf[word] = floor
    return {"chunks": chunks, "lengths": lengths, "tfs": tfs, "avg_len": avg_length, "df": df, "idf": idf, "tokenizer": tokenizer}


def search(index, query, k):
    query_words = index["tokenizer"](query)

    results = []
    for i in range(len(index["chunks"])):
        tf_count = index["tfs"][i]
        length = index["lengths"][i]

        score = 0
        for word in query_words:
            tf = tf_count.get(word, 0)
            if tf == 0:
                continue
            #  tf_part = tf × (k1+1) / ( tf + k1 × (1 − b + b × len / avg_len) )
            tf_part = tf * (K1 + 1) / (tf + K1 * (1 - B + B * length / index["avg_len"]))
            score += index["idf"][word] * tf_part

        results.append((score, i))

    results.sort(reverse=True)

    top = []
    for score, i in results[:k]:
        top.append((index["chunks"][i], score))   # return the chunk itself, not just its position
    return top

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    settings = config.load_config()
    index = build_index(chunker.load_chunks(settings["index_dir"]), tokenize)
    # index = build_index(chunker.load_chunks(settings["index_dir"]), tokenize_split)

    lib_index = []
    for c in index["chunks"]:
        lib_index.append(index["tokenizer"](c["text"]))

    ques = questions.load_questions(settings["questions_file"])

    library = BM25Okapi(lib_index)
    for q in ques:

        if q["id"] not in ["q01", "q13", "q19"]:
            continue

        print(q["id"], q["question"])
        scores = library.get_scores(index["tokenizer"](q["question"]))

        for chunk, score in search(index, q["question"], 5):
            i = index["chunks"].index(chunk)
            scores[i]
            print(f"  ours {score:.3f}   library {scores[i]:.3f}   {chunk['chunk_id']}")

    