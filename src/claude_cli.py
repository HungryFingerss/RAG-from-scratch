import json
import subprocess

# One place for calling Claude Code as a judge (used by judge.py and grounded.py).


def ask(prompt, model, timeout=120):
    # Returns (reply_text, "") on success, or (None, "error message").
    command = [
        "claude", "-p",
        "--tools", "",
        "--model", model,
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
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return None, f"judge timed out after {timeout} seconds"
    except FileNotFoundError:
        return None, "the claude command was not found"

    if result.returncode != 0:
        return None, f"claude exited with code {result.returncode}: {result.stderr.strip()}"
    return result.stdout, ""


def cut_json(reply):
    # Cut out the JSON object: from the first { to the last }. Anything around it is ignored.
    # Returns (data, "") or (None, "error message").
    start = reply.find("{")
    end = reply.rfind("}")
    if start == -1 or end == -1:
        return None, f"no JSON in the reply: {reply}"
    try:
        return json.loads(reply[start:end + 1]), ""
    except json.JSONDecodeError:
        return None, f"the JSON did not parse: {reply}"
