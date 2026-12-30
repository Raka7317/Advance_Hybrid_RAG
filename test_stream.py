
import requests
import json


url = "http://127.0.0.1:8000/chat/stream"

payload = {
    "user_id": "user_001",
    "thread_id": "stream_test_1",
    "question": "What is faithfulness in RAG?"
}

response = requests.post(
    url,
    json=payload,
    stream=True
)

print("\nStreaming answer:\n")

for line in response.iter_lines(decode_unicode=True):

    if not line:
        continue

    if line.startswith("data: "):

        data = line[6:]

        if data == "[DONE]":
            break

        result = json.loads(data)

        if "content" in result:
            print(result["content"], end="", flush=True)

        elif "error" in result:
            print("\nError:", result["error"])

print("\n")
