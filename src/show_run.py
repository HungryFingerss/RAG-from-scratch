import sys
import json
import questions
import config

sys.stdout.reconfigure(encoding="utf-8")

settings = config.load_config()
golden = {q["id"]: q for q in questions.load_questions(settings["questions_file"])}

trace_path = sys.argv[1]

with open(trace_path, encoding="utf-8") as f:
    for line in f:
        t = json.loads(line)
        q = golden[t["question_id"]]
        print("=" * 80)
        print(t["question_id"], "|", t["type"], "|", t["question"])
        print("GOLDEN:", q["answer"] or "(not in the documents)")
        print("MODEL: ", t["answer"] if not t["error"] else "ERROR")
