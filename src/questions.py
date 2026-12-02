import csv
import config

def load_questions(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))

if __name__ == "__main__":
    settings = config.load_config()
    questions = load_questions(settings["questions_file"])

    print("questions:", len(questions))
    print("first:", questions[0]["id"], "|", questions[0]["question"])

    counts = {}
    for q in questions:
      counts[q["type"]] = counts.get(q["type"], 0) + 1
    print("by type:", counts)