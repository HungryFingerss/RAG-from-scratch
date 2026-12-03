import sys
import json

# Phrases that mean "the model refused / said it doesn't know".
# Lowercase, with straight apostrophes. Add more when you find a refusal that slips through.
REFUSAL_PHRASES = [
    "i don't know",
    "i do not know",
    "i don't have",
    "i do not have",
    "not certain",
    "not sure",
    "i'm unable to",
    "i cannot answer",
]


def clean(text):
    text = text.lower()
    text = text.replace("’", "'")  # curly apostrophe ’ -> straight '
    return text


def run_checks(trace):
    answer = trace["answer"]

    has_error = trace["error"] != ""
    is_empty = answer is None or answer.strip() == ""

    refused = False
    if not is_empty:
        cleaned = clean(answer)
        for phrase in REFUSAL_PHRASES:
            if phrase in cleaned:
                refused = True
                break

    return {"has_error": has_error, "is_empty": is_empty, "refused": refused}


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    trace_path = sys.argv[1]

    with open(trace_path, encoding="utf-8") as f:
        for line in f:
            trace = json.loads(line)
            if trace["type"] == "none":
                print(trace["question_id"], run_checks(trace))
