import sys
import json
import subprocess
import config
import questions

SETTINGS = config.load_config()
JUDGE_PROMPT_VERSION = "judge_v1"
VERDICTS = ["correct", "partial", "wrong", "refused"]

with open(f"prompts/{JUDGE_PROMPT_VERSION}.txt", encoding="utf-8") as f:
    TEMPLATE = f.read()


def failed(message):
    return {"verdict": None, "reason": None, "judge_error": message}


def judge(question, golden, evidence, answer):
    prompt = TEMPLATE.format(question=question, golden=golden, evidence=evidence, answer=answer)

    command = [
        "claude", "-p",
        "--tools", "",
        "--model", SETTINGS["judge_model"],
        "--no-session-persistence",
    ]

    # Run Claude Code; the prompt goes in through stdin (input=...), not on the command line.
    try:
        result = subprocess.run(
            command,
            input=prompt,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=120,
        )
    except subprocess.TimeoutExpired:
        return failed("judge timed out after 120 seconds")
    except FileNotFoundError:
        return failed("the claude command was not found")

    if result.returncode != 0:
        return failed(f"claude exited with code {result.returncode}: {result.stderr.strip()}")

    # Cut out the JSON: from the first { to the last }. Anything around it is ignored.
    reply = result.stdout
    start = reply.find("{")
    end = reply.rfind("}")
    if start == -1 or end == -1:
        return failed(f"no JSON in the reply: {reply}")

    try:
        data = json.loads(reply[start:end + 1])
    except json.JSONDecodeError:
        return failed(f"the JSON did not parse: {reply}")

    verdict = data.get("verdict")
    if verdict not in VERDICTS:
        return failed(f"invalid verdict: {reply}")

    return {"verdict": verdict, "reason": data.get("reason"), "judge_error": ""}


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")

    q01 = questions.load_questions(SETTINGS["questions_file"])[0]

    print("Test 1, expected wrong:")
    print(judge(q01["question"], q01["answer"], q01["evidence"],
                "A Form 1-A medical fitness certificate is valid for six months from the date it is issued."))

    print("Test 2, expected correct:")
    print(judge(q01["question"], q01["answer"], q01["evidence"],
                "It is valid for 12 months from the date of issue."))
