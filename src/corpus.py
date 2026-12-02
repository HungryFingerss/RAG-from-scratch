import os
import config

def load_corpus(corpus_dir):
    corpus = {}
    for file_name in sorted(os.listdir(corpus_dir)):
        if not file_name.endswith(".txt"):
            continue
        path = os.path.join(corpus_dir, file_name)
        with open(path, encoding="utf-8") as f:
            corpus[file_name] = f.read()
    return corpus

if __name__ == "__main__":
    settings = config.load_config()
    corpus = load_corpus(settings['corpus_dir'])
    print(f"{'FILE':<50} {'CHARS':>8} {'TOKENS~':>8}")
    total_chars = 0
    for file_name, text in corpus.items():
        chars = len(text)
        total_chars += chars
        print(f"{file_name:<50} {chars:>8} {chars // 4:>8}")

    print(f"{'TOTAL':<50} {total_chars:>8} {total_chars // 4:>8}")