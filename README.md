---
title: Ask About Ariya
sdk: gradio
sdk_version: "6.31.0"
python_version: "3.12"
app_file: app.py
pinned: false
---

# Ask About Ariya

A chatbot on my portfolio, [ariyabriscoe.dev](https://ariyabriscoe.dev), that
answers questions about my courses, projects and experience. It only uses what's
on the site, links to the pages each answer came from, and says so when the site
doesn't cover a question instead of guessing.

Built for the Generative AI with Large Language Models certificate
(DeepLearning.AI and AWS). More notes are in the
[project notes](https://github.com/ryebriscoe/ryebriscoe.github.io/tree/main/docs/rag-chatbot).

## How it works

It's a RAG (retrieval-augmented generation) pipeline built with LangChain: find
the right parts of the site first, then have a model answer from only those parts.

1. **Load.** The site publishes all its pages as one JSON file. The bot reloads it every hour, so site edits show up without a redeploy.
2. **Split.** Each page is cut into chunks of up to 200 words.
3. **Embed.** Each chunk is turned into numbers that capture its meaning (`bge-small-en-v1.5`, runs locally).
4. **Search.** The question is embedded the same way, and the 4 best-matching chunks are picked (meaning plus a small keyword bonus). If nothing matches well enough, the bot says the site doesn't cover it.
5. **Answer.** `gpt-oss-20b` on Groq writes a 2 to 4 sentence answer from those chunks only, streamed word by word.
6. **Cite.** Up to 3 source pages are linked, picked by how closely they match the answer.

| Step | LangChain piece | File |
|---|---|---|
| Load | `BaseLoader` | `rag/loader.py` |
| Split | `RecursiveCharacterTextSplitter` | `rag/chunker.py` |
| Embed and search | `InMemoryVectorStore` | `rag/index.py` |
| Prompt | `ChatPromptTemplate` | `rag/prompt.py` |
| Answer | `ChatGroq` | `rag/groq.py` |

The web app (`app.py`) runs on a Hugging Face Space, and the chat box on the site
talks to it. Each visitor gets 10 questions a minute and 100 a day. All settings
are in `config.yaml`.

## Evaluation

`eval/questions.yaml` has 32 questions with the words a correct answer must (or
must not) contain:

| Group | Count | Passes when |
|---|---|---|
| Answerable | 16 | The answer has the right facts |
| Status | 5 | It gets "completed" vs "in progress" right |
| Unanswerable | 6 | About me, but not on the site: it says so instead of guessing |
| Off-topic | 5 | Not about me at all: it refuses |

Results for this version (December 2026, 3 runs):

| Metric | Score |
|---|---|
| Retrieval hit (right page found) | 100% |
| Answer accuracy | 100% |
| Unanswerable handled | 100% |
| Off-topic refused | 100% |
| Time to first word | about 0.6 s |

What the eval caught along the way:

- **Missing content, not a code bug.** "What has he built with Java?" kept failing because the part of the CST 438 page that search returned never said "Spring Boot". Adding it to the site fixed it.
- **A wrong test.** A correct "still in progress" answer was marked wrong because the check wanted the word "currently". The check was fixed, not the bot.
- **Run-to-run noise.** Setting the answer temperature to 0 made runs repeatable.

## Run it

```bash
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r requirements-dev.txt
pytest tests
python -m rag.explain "What has he built with Java?"
```

`rag.explain` shows which chunks the search picked for a question and why.

To run the eval, put `GROQ_API_KEY=gsk_...` in a `.env` file (git ignores it), load it
into your shell, then:

```bash
python -m eval.run_eval --mode retrieval --label "search only"     # free, no API key
python -m eval.run_eval --mode groq --label "full pipeline"        # local pipeline + Groq
python -m eval.run_eval --mode space --space <user>/ask-about-ariya --label "live"
```

Each run prints one results row and saves the details to `eval/results/`.
