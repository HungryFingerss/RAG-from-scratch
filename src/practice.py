import llm
import questions


all_questions = questions.load_questions("eval/test_questions.csv")
first = all_questions[0]

with open("prompts/answer_closed_v1.txt", encoding="utf-8") as f:
    template = f.read()

prompt = template.format(question=first["question"])
print(prompt)

result = llm.chat([{"role": "user", "content": prompt}])
print(result["answer"])