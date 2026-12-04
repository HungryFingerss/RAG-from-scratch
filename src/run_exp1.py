import sys
import config
import corpus
import questions
import runner

FAQ_FILES = [
    "Chhattisgarh_Transport_FAQ.txt",
    "Delhi_Transport_Department_Driving_Licence.txt",
    "Puducherry_Transport_Help.txt",
    "TamilNadu_LL_FAQ.txt",
]


def build_documents(corpus_texts, file_names):
    # Each file under its own name, so the model knows which state a rule comes from.
    parts = []
    for name in file_names:
        parts.append(f"=== {name} ===\n{corpus_texts[name]}")
    return "\n\n".join(parts)


def answerable_from(q, file_names):
    # True if every source of this question is inside the given files.
    if q["source_file"] not in file_names:
        return False
    second = q["source_file_2"].strip()
    return second == "" or second in file_names


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")

    if len(sys.argv) != 2 or sys.argv[1] not in ["1b", "1c", "1d"]:
        print("usage: python src/run_exp1.py 1b   (all 6 files, q01 only)")
        print("       python src/run_exp1.py 1c   (4 FAQ files, FAQ questions + none)")
        print("       python src/run_exp1.py 1d   (4 FAQ files, none only, 1A's instruction)")
        sys.exit(1)

    which = sys.argv[1]
    settings = config.load_config()
    corpus_texts = corpus.load_corpus(settings["corpus_dir"])
    all_questions = questions.load_questions(settings["questions_file"])

    # Each experiment sets its own files, questions, prompt and sleep.
    if which == "1b":
        file_names = list(corpus_texts.keys())  # all 6
        chosen = [q for q in all_questions if q["id"] == "q01"]
        prompt_version = "answer_book_v1"
        sleep_s = 0
    elif which == "1c":
        file_names = FAQ_FILES
        chosen = [q for q in all_questions
                  if q["type"] == "none" or answerable_from(q, file_names)]
        prompt_version = "answer_book_v1"
        sleep_s = 60
    else:
        # 1d: same as 1c, but only the none questions and 1A's instruction.
        file_names = FAQ_FILES
        chosen = [q for q in all_questions if q["type"] == "none"]
        prompt_version = "answer_book_unsure_v1"
        sleep_s = 60

    documents = build_documents(corpus_texts, file_names)

    # Look before you send.
    print(f"exp{which}: {len(file_names)} files, prompt {prompt_version}")
    print(f"documents: {len(documents):,} chars, ~{len(documents) // 4:,} tokens (estimate)")
    print(f"questions ({len(chosen)}): {' '.join(q['id'] for q in chosen)}")
    print()

    # make_prompt for this experiment: it reads `documents` from just above.
    def book_prompt(template, q):
        return template.format(documents=documents, question=q["question"])

    runner.run("exp" + which, prompt_version, chosen, book_prompt, sleep_s)
