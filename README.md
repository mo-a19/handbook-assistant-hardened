# Handbook assistant

Add your company documents, ask questions in normal words, and see which parts of the documents the answer came from. Questions about other subjects are refused.

**Stack:** Python, FastAPI, LangChain, NumPy, SQLite, plain JavaScript, pytest.

## How it works

1. An administrator adds Markdown or text files. They are cut into small parts by heading.
2. The AI service turns each part into a vector. Parts and vectors are kept in one SQLite file.
3. For a question, the AI first decides if it is about the company. If not, the app stops there.
4. The four closest parts go to the AI, which answers with those parts and nothing else.

## What was fixed

This started as an open-source example. Reading the code showed these problems. The server was then rewritten. Each fix has a test, unless it says otherwise.

| Problem | Now |
| --- | --- |
| Anyone could type an address, and the server sent its secret AI key there | The address and key are set on the server only |
| No login: anyone could replace or delete all documents and spend the AI budget | One password for administrators, one for readers |
| The search index was a pickle file. Opening a changed pickle file runs the code in it | Plain numbers in SQLite |
| Documents could be replaced while someone was searching them | Each change happens completely or not at all |
| A new upload removed all older documents | Documents are added, and replaced only by the same name |
| Long sections were never cut, so one long section could make the whole upload fail | Parts of at most 1,500 characters that keep their heading |
| Error text from the AI service was shown to visitors | A plain message for visitors, only the status in the log |
| Vectors from two AI models could be mixed | Documents remember their model and ask to be added again |
| No limits | Limits on questions, wrong passwords, file size and number of files |
| The AI key could be saved in the browser | The browser never sees it (no automatic test) |
| The page, messages and prompts were only in Chinese | English page. Answers follow the language of the question (not tested with a real model) |

## Try it free on your computer

You need Python 3.12 or newer. This uses a small stand-in for the AI service. It only compares words and copies the best sentence, so its answers are simple, but every step of the app is used.

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
cp .env.example .env.local
```

In `.env.local`, set `MODEL_BASE_URL=http://127.0.0.1:9100/v1`, any text as `MODEL_API_KEY`, and two different passwords of at least 16 characters. Then start both programs, each in its own terminal:

```bash
python -m demo.model_server
uvicorn --factory app.main:create_app
```

Open http://127.0.0.1:8000, sign in with the administrator password and add `examples/employee-handbook.md`.

## Use a real AI service

Put the address, key and model names of any service that speaks the OpenAI protocol in `.env.local`. Your documents and questions are then sent to that service, and it may cost money. Add your documents again after changing `EMBEDDING_MODEL`.

## Checks

```bash
ruff check . && ruff format --check . && mypy && pytest
```

29 tests. They talk to the stand-in over a real connection. GitHub runs the same checks on every push.

## Limits

- Not tested with a real AI model. How good the answers are, and how well other subjects are refused, depends on the model you choose.
- Two shared passwords, not one account for each person. Use https when it is online.
- Limits are counted in memory by address. Behind a proxy, start uvicorn with `--proxy-headers` and `--forwarded-allow-ips`, or all visitors share one limit.
- Every search compares all parts. That is fine for a few thousand parts, not for millions.
- The browser sends the conversation, so a reader can change it. It is only used to understand the question.

## License

MIT, see [LICENSE](LICENSE). Based on [langchain-advanced-rag](https://github.com/marc-ing/langchain-advanced-rag).
