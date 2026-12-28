"""FastAPI application. No repository code is executed."""

from collections import OrderedDict
from pathlib import Path
from threading import Lock
import os
import secrets
import time
from urllib.error import HTTPError, URLError
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from .core import Index, chunk_files, load_github, source_dict, eligible
from .answers import answer

ROOT = Path(__file__).parent
app = FastAPI(title="RepoLens", version="1.0.0")
app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")
cache = OrderedDict()
lock = Lock()


class IndexRequest(BaseModel):
    repo: str = Field(default="", max_length=250)
    demo: bool = False
    dense: bool = False


class AskRequest(BaseModel):
    index_id: str = Field(min_length=20, max_length=80)
    question: str = Field(min_length=2, max_length=1500)
    top_k: int = Field(default=5, ge=1, le=8)
    api_key: str = Field(default="", max_length=200)
    model: str = Field(default="gemini-2.5-flash", max_length=80)


@app.get("/")
def home():
    return FileResponse(ROOT / "static/index.html")


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.post("/api/index")
def build(req: IndexRequest):
    start = time.perf_counter()
    try:
        if req.demo:
            root = ROOT / "sample"
            files = {
                p.relative_to(root).as_posix(): p.read_text()
                for p in root.rglob("*")
                if p.is_file() and eligible(p.relative_to(root).as_posix())
            }
            slug, sha = "sample/checkout-service", ""
        else:
            slug, sha, files = load_github(req.repo)
        chunks = chunk_files(files)
        idx = Index(chunks, req.dense)
    except HTTPError as exc:
        raise HTTPException(
            400,
            f"GitHub returned HTTP {exc.code}. Check that the repository is public and accessible.",
        ) from None
    except (URLError, TimeoutError):
        raise HTTPException(
            503, "GitHub could not be reached. Try the built-in sample or retry later."
        ) from None
    except ImportError:
        raise HTTPException(
            400, "Install requirements-dense.txt before enabling semantic mode."
        ) from None
    except Exception as exc:
        raise HTTPException(400, str(exc)[:300]) from None
    token = secrets.token_urlsafe(24)
    with lock:
        cache[token] = (idx, slug, sha)
        while len(cache) > 3:
            cache.popitem(last=False)
    return {
        "index_id": token,
        "repo": slug,
        "commit": sha,
        "files": len(files),
        "chunks": len(chunks),
        "paths": sorted(files),
        "mode": "Semantic + lexical" if req.dense else "Lexical vector search",
        "elapsed_ms": round((time.perf_counter() - start) * 1000),
    }


@app.post("/api/ask")
def ask(req: AskRequest):
    started = time.perf_counter()
    with lock:
        item = cache.get(req.index_id)
        if item:
            cache.move_to_end(req.index_id)
    if not item:
        raise HTTPException(404, "Index expired. Index the repository again.")
    idx, slug, sha = item
    if not req.question.strip():
        raise HTTPException(400, "Enter a question.")
    matches = idx.search(req.question, req.top_k)
    sources = [source_dict(c, score, slug, sha) for c, score in matches]
    key = req.api_key.strip() or os.getenv("GEMINI_API_KEY", "")
    warning = None
    try:
        result = answer(req.question, sources, key, req.model)
    except Exception:
        result = answer(req.question, sources)
        warning = "Generation unavailable or citations invalid. Relevant source excerpts are still available."
    return {
        **result,
        "sources": sources,
        "elapsed_ms": round((time.perf_counter() - started) * 1000),
        "warning": warning,
    }
