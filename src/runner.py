import os
import json
import time
import shutil
from datetime import datetime
import config
import llm

SETTINGS = config.load_config()


def run(exp_name, prompt_version, question_list, make_prompt, sleep_s):
    # --- 1. A new folder for this run, with a copy of the config ---
    run_id = datetime.now().strftime("%Y-%m-%d_%H-%M-%S") + "_" + exp_name
    run_dir = os.path.join(SETTINGS["runs_dir"], run_id)
    os.makedirs(run_dir)
    shutil.copy("config.yaml", os.path.join(run_dir, "config.yaml"))
    print("created:", run_dir)

    # --- 2. Read the prompt template once ---
    with open(f"prompts/{prompt_version}.txt", encoding="utf-8") as f:
        template = f.read()

    trace_path = os.path.join(run_dir, "traces.jsonl")

    # --- 3. Ask every question, save one line each ---
    for i, q in enumerate(question_list):
        # The experiment decides what goes into the prompt. The runner just sends it.
        prompt = make_prompt(template, q)

        # Same fields as exp1a, so evaluate.py works on every run unchanged.
        trace = {
            "run_id": run_id,
            "question_id": q["id"],
            "type": q["type"],
            "question": q["question"],
            "answer": None,
            "prompt_tokens": None,
            "completion_tokens": None,
            "latency_ms": None,
            "prompt_version": prompt_version,
            "error": "",
        }

        try:
            result = llm.chat([{"role": "user", "content": prompt}])
            trace["answer"] = result["answer"]
            trace["prompt_tokens"] = result["prompt_tokens"]
            trace["completion_tokens"] = result["completion_tokens"]
            trace["latency_ms"] = result["latency_ms"]
        except llm.LLMError as e:
            # A failed call is a result too: save it, don't crash.
            trace["error"] = str(e)

        with open(trace_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(trace, ensure_ascii=False) + "\n")

        if trace["error"]:
            print(f"{q['id']}  ERROR  {trace['error'][:150]}")
        else:
            print(f"{q['id']}  ok     prompt_tokens={trace['prompt_tokens']}")

        # Sleep between calls, but not after the last one.
        is_last = i == len(question_list) - 1
        if not is_last:
            time.sleep(sleep_s)

    # --- 4. Tell the caller where the results are ---
    print("done:", trace_path)
    return run_dir
