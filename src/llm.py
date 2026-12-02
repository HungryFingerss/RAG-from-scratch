import os
from dotenv import load_dotenv
import requests
import time
import config

load_dotenv()


SETTINGS = config.load_config()
url= "https://api.groq.com/openai/v1/chat/completions"
headers = {"Authorization" : f"Bearer {os.getenv("GROQ_API_KEY")}"}


class LLMError(Exception):
    pass


def chat(messages):
      body = {
          "model": SETTINGS["answer_model"],
          "temperature": SETTINGS["temperature"],
          "messages": messages,
      }

      for attempt in range(3):
          start = time.perf_counter()
          try:
              response = requests.post(url, headers=headers, json=body, timeout=60)
          except requests.exceptions.RequestException as e:
              if attempt == 2:
                  raise LLMError(f"network error: {e}")
              time.sleep(2)
              continue
          latency_ms = round((time.perf_counter() - start) * 1000)

          if response.status_code == 429 or response.status_code >= 500:
              if attempt == 2:
                  raise LLMError(f"status {response.status_code}: {response.text}")
              wait = float(response.headers.get("retry-after", 5))
              time.sleep(wait + 1)
              continue

          if response.status_code != 200:
              raise LLMError(f"status {response.status_code}: {response.text}")

          data = response.json()
          return {
              "answer": data["choices"][0]["message"]["content"],
              "prompt_tokens": data["usage"]["prompt_tokens"],
              "completion_tokens": data["usage"]["completion_tokens"],
              "latency_ms": latency_ms,
          }


if __name__ == "__main__":
    result = chat([{"role": "user", "content": "How long is a Form 1-A medical certificate valid in India?"}])
    print(result)