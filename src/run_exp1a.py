import os
import json
import time
import shutil
from datetime import datetime
import config
import questions
import llm

PROMPT_VERSION = "answer_closed_v1"

settings = config.load_config()

# --- Part A: a new folder for this run ---
run_id = datetime.now().strftime("%Y-%m-%d_%H-%M-%S") + "_exp1a"
run_dir = os.path.join(settings["runs_dir"], run_id)
os.makedirs(run_dir)
shutil.copy("config.yaml", os.path.join(run_dir, "config.yaml"))
print("created:", run_dir)

# --- Part B: ask every question, save one line each ---
with open(f"prompts/{PROMPT_VERSION}.txt", encoding="utf-8") as f:
  template = f.read()

all_questions = questions.load_questions(settings["questions_file"])
trace_path = os.path.join(run_dir, "traces.jsonl")

for q in all_questions:
    prompt = template.format(question=q["question"])

    trace = {   
        "run_id": run_id,
        "question_id": q["id"],
        "type": q["type"],
        "question": q["question"],
        "answer": None,
        "prompt_tokens": None,
        "completion_tokens": None,
        "latency_ms": None,
        "prompt_version": PROMPT_VERSION,
        "error": "",
      }

    try:
        result = llm.chat([{"role": "user", "content": prompt}])
        trace["answer"] = result["answer"]
        trace["prompt_tokens"] = result["prompt_tokens"]
        trace["completion_tokens"] = result["completion_tokens"]
        trace["latency_ms"] = result["latency_ms"]
    except llm.LLMError as e:
        trace["error"] = str(e)

    with open(trace_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(trace, ensure_ascii=False) + "\n")

    print(q["id"], "ERROR" if trace["error"] else "ok")
    time.sleep(2)

print("done:", trace_path)