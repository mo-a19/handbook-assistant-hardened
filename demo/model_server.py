"""A free stand-in for an AI service, for trying the app and for the tests.

It speaks the OpenAI protocol but holds no real AI: it compares words and copies the
sentence that fits best. Start it with: python -m demo.model_server
"""

import re
import zlib
from typing import Any

import numpy as np
from fastapi import FastAPI, Header, HTTPException, Request

SIZE = 512
COMMON = set(
    "a an and are as at be by can do does for from get have how i if in is it me my of on or "
    "our the their this to we what when who will with you your many much".split()
)

app = FastAPI()
seen_keys: list[str | None] = []


def words(text: str) -> list[str]:
    found = re.findall(r"\w+", text.lower())
    return [re.sub(r"(ies|es|s)$", "", word) for word in found if word not in COMMON]


def vector(text: str) -> list[float]:
    counts = np.zeros(SIZE)
    for word in words(text):
        counts[zlib.crc32(word.encode()) % SIZE] += 1
    return [float(value) for value in counts]


def reply(messages: list[dict[str, Any]]) -> str:
    system, human = str(messages[0]["content"]), str(messages[-1]["content"])
    question = human.rpartition("Question:\n")[2]
    if "one word: yes or no" in system:
        return (
            "no" if re.search(r"\b(poem|song|joke|weather|capital)\b", question.lower()) else "Yes."
        )
    context = human.partition("Documents:\n")[2].rpartition("\n\nQuestion:")[0]
    wanted = set(words(question))
    sentences = [
        line.strip()
        for line in re.split(r"(?<=[.!?])\s+|\n", context)
        if line.strip() and not line.startswith(("[", "#"))
    ]
    best = max(sentences, key=lambda line: len(wanted & set(words(line))), default="")
    if not wanted & set(words(best)):
        return "The documents do not say anything about this."
    return best


@app.post("/v1/embeddings")
async def embeddings(request: Request, authorization: str | None = Header(None)) -> dict[str, Any]:
    seen_keys.append(authorization)
    body = await request.json()
    if body["model"] == "broken":
        raise HTTPException(401, "Wrong key sk-secret-part-of-the-key")
    texts = [body["input"]] if isinstance(body["input"], str) else body["input"]
    data = [
        {"object": "embedding", "index": i, "embedding": vector(text)}
        for i, text in enumerate(texts)
    ]
    usage = {"prompt_tokens": 0, "total_tokens": 0}
    return {"object": "list", "model": body["model"], "data": data, "usage": usage}


@app.post("/v1/chat/completions")
async def chat(request: Request) -> dict[str, Any]:
    body = await request.json()
    message = {"role": "assistant", "content": reply(body["messages"])}
    return {
        "id": "demo",
        "object": "chat.completion",
        "created": 0,
        "model": body["model"],
        "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=9100)
