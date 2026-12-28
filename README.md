# RepoRipper

Ask questions about a public GitHub repository in everyday English. RepoRipper searches the code and runs Qwen2.5-Coder-0.5B-Instruct on your computer to explain what it finds. No API key is required.

## Run locally

Use Python 3.11 or 3.12. From the project directory, run

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m uvicorn repolens.app:app --reload
```

Open http://127.0.0.1:8000 and choose **Try sample repository**. Ask “What happens when an item is out of stock?” Expand a file in **Source evidence** to check the explanation.

The first answer downloads roughly 1 GB of model weights from Hugging Face. Allow extra space for PyTorch. Later questions reuse the model in memory. CPU generation can take a minute or more. If the model cannot run, the app shows available documentation with a warning.

## Use your own repository

Paste a public GitHub URL and click **Index repository**. Confirm the repository name before asking a question. If your network blocks GitHub downloads, use **Code → Download ZIP** on GitHub and **Import GitHub ZIP** here. ZIP imports show local line numbers. URL imports link to the indexed commit.

## How answers work

1. Read supported text files from the archive without executing repository code.
2. Split Python files at class and function boundaries. Split longer sections into overlapping windows.
3. Rank windows using word and character TF-IDF similarity. For semantic search, install `requirements-dense.txt` and enable MiniLM with FAISS before indexing.
4. Send up to two retrieved excerpts to the local model. The sources panel lets you inspect the matches separately.

The browser uses local inference. The API still accepts an explicit Gemini key for compatibility. Only that option sends the question and excerpts to Google.

Each question is independent. The model can miss context, misread arithmetic or invent details. Check important claims against the source. Search scores measure similarity. They do not measure answer accuracy.

## Tests

```bash
python -m pip install -r requirements-dev.txt
python -m unittest discover -s tests -v
python -m scripts.evaluate
```

The tests mock generation so they can run without weights. The evaluation measures file retrieval on six sample questions. It does not evaluate generated prose.

## Limits

Run locally with one server worker. Three recent indexes are kept in memory. Archive limits are 25 MiB compressed, 400 eligible files, 4 MB of text and 2,500 chunks. Larger projects may be partially indexed. There is no authentication or rate limiting.
