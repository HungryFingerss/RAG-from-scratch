import sys
import config
import questions
import claude_cli

SETTINGS = config.load_config()
JUDGE_PROMPT_VERSION = "judge_v2"
VERDICTS = ["correct", "partial", "wrong", "refused"]

with open(f"prompts/{JUDGE_PROMPT_VERSION}.txt", encoding="utf-8") as f:
    TEMPLATE = f.read()


def failed(message):
    return {"verdict": None, "reason": None, "judge_error": message}


def judge(question, golden, evidence, answer):
    prompt = TEMPLATE.format(question=question, golden=golden, evidence=evidence, answer=answer)

    # Calling Claude Code and cutting out the JSON live in claude_cli.py (shared with grounded.py).
    reply, error = claude_cli.ask(prompt, SETTINGS["judge_model"])
    if error:
        return failed(error)
    data, error = claude_cli.cut_json(reply)
    if error:
        return failed(error)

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
