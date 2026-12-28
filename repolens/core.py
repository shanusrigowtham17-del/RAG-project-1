"""Bounded repository ingestion, line-aware chunking, and hybrid search."""

from __future__ import annotations
import ast
import io
import json
import re
import ssl
import certifi
import stat
import zipfile
from dataclasses import dataclass
from pathlib import PurePosixPath
from urllib.parse import quote, urlsplit
from urllib.request import Request, HTTPSHandler, HTTPRedirectHandler, build_opener
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

MAX_ARCHIVE = 25 * 1024 * 1024
MAX_FILE = 160_000
MAX_TOTAL = 4_000_000
MAX_FILES = 400
MAX_CHUNKS = 2500
SKIP_DIRS = {
    ".git",
    ".github",
    "node_modules",
    "vendor",
    "dist",
    "build",
    "__pycache__",
    ".venv",
    "venv",
    "coverage",
    ".next",
}
EXTENSIONS = {
    ".py",
    ".js",
    ".jsx",
    ".ts",
    ".tsx",
    ".java",
    ".go",
    ".rs",
    ".c",
    ".cpp",
    ".h",
    ".hpp",
    ".cs",
    ".rb",
    ".php",
    ".swift",
    ".kt",
    ".sql",
    ".md",
    ".rst",
    ".txt",
    ".toml",
    ".yaml",
    ".yml",
    ".json",
    ".html",
    ".css",
    ".sh",
}
SECRET_NAMES = {
    "credentials.json",
    "secrets.json",
    "package-lock.json",
    "yarn.lock",
    "pnpm-lock.yaml",
    "poetry.lock",
    "id_rsa",
    "id_ed25519",
}
SECRET_RE = re.compile(
    r"(?i)(?:api[_-]?key|secret|password|access[_-]?token)\s*[:=]\s*['\"]([\w/+=.-]{16,})['\"]"
)


@dataclass(frozen=True)
class Chunk:
    path: str
    start: int
    end: int
    text: str
    symbol: str = ""


def parse_repo(value: str) -> tuple[str, str]:
    value = value.strip()
    if not value.startswith("https://"):
        value = "https://github.com/" + value
    url = urlsplit(value)
    if (
        url.scheme != "https"
        or url.netloc.lower() != "github.com"
        or url.query
        or url.fragment
    ):
        raise ValueError("Use a public GitHub URL like https://github.com/owner/repo.")
    parts = url.path.strip("/").split("/")
    if len(parts) != 2:
        raise ValueError("Provide the repository root, not a branch or file URL.")
    owner, repo = parts
    repo = repo.removesuffix(".git")
    if (
        not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9-]{0,38}", owner)
        or not re.fullmatch(r"[A-Za-z0-9_.-]{1,100}", repo)
        or repo in {".", ".."}
    ):
        raise ValueError("Invalid GitHub owner or repository.")
    return owner, repo


class GitHubRedirectHandler(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        target = urlsplit(newurl)
        if target.scheme != "https" or target.netloc not in {
            "api.github.com",
            "codeload.github.com",
        }:
            raise ValueError("Unexpected GitHub redirect.")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def fetch_bytes(url: str, limit: int) -> bytes:
    req = Request(
        url,
        headers={"User-Agent": "RepoRipper/1.0", "Accept": "application/vnd.github+json"},
    )
    context = ssl.create_default_context()
    context.load_verify_locations(cafile=certifi.where())
    opener = build_opener(GitHubRedirectHandler(), HTTPSHandler(context=context))
    with opener.open(req, timeout=60) as response:
        target = urlsplit(response.geturl())
        if target.scheme != "https" or target.hostname not in {
            "api.github.com",
            "codeload.github.com",
        }:
            raise ValueError("Unexpected archive host.")
        data = response.read(limit + 1)
    if len(data) > limit:
        raise ValueError("Repository archive exceeds the size limit.")
    return data


def eligible(path: str) -> bool:
    p = PurePosixPath(path)
    return (
        not p.is_absolute()
        and ".." not in p.parts
        and not any(s.startswith(".") or s.lower() in SKIP_DIRS for s in p.parts)
        and p.name.lower() not in SECRET_NAMES
        and "secret" not in p.name.lower()
        and (
            p.suffix.lower() in EXTENSIONS
            or p.name in {"Dockerfile", "Makefile", "LICENSE"}
        )
    )


def read_archive(data: bytes) -> dict[str, str]:
    files: dict[str, str] = {}
    total = 0
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        entries = archive.infolist()
        if len(entries) > 20000:
            raise ValueError("Archive has too many entries.")
        entries.sort(
            key=lambda e: (
                not PurePosixPath(e.filename).name.lower().startswith("readme"),
                e.filename,
            )
        )
        for entry in entries:
            parts = PurePosixPath(entry.filename).parts
            if (
                len(parts) < 2
                or entry.is_dir()
                or stat.S_ISLNK(entry.external_attr >> 16)
            ):
                continue
            path = "/".join(parts[1:])
            if not eligible(path) or entry.file_size > MAX_FILE or entry.file_size == 0:
                continue
            if total + entry.file_size > MAX_TOTAL or len(files) >= MAX_FILES:
                break
            with archive.open(entry) as stream:
                raw = stream.read(MAX_FILE + 1)
            if len(raw) > MAX_FILE or b"\x00" in raw:
                continue
            try:
                body = raw.decode("utf-8")
            except UnicodeDecodeError:
                continue
            if SECRET_RE.search(body):
                if path.lower() not in {"readme.md", "readme.rst", "readme.txt"}:
                    continue
                body = SECRET_RE.sub("[redacted]", body)
            files[path] = body
            total += len(raw)
    if not files:
        raise ValueError("No supported, readable source files found.")
    return files


def load_github(value: str) -> tuple[str, str, dict[str, str]]:
    owner, repo = parse_repo(value)
    slug = f"{owner}/{repo}"
    meta = json.loads(
        fetch_bytes(f"https://api.github.com/repos/{slug}/commits/HEAD", 2_000_000)
    )
    sha = meta.get("sha", "")
    if not re.fullmatch(r"[0-9a-f]{40}", sha):
        raise ValueError("Could not resolve repository commit.")
    archive = fetch_bytes(f"https://codeload.github.com/{slug}/zip/{sha}", MAX_ARCHIVE)
    return slug, sha, read_archive(archive)


def chunk_files(
    files: dict[str, str], size: int = 65, overlap: int = 12
) -> list[Chunk]:
    if not 0 <= overlap < size:
        raise ValueError("Overlap must be smaller than chunk size.")
    result = []
    for path, body in files.items():
        lines = body.splitlines()
        if not lines:
            continue
        boundaries = {0, len(lines)}
        symbols = {}
        if path.endswith(".py"):
            try:
                for node in ast.parse(body).body:
                    if isinstance(
                        node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
                    ):
                        pos = (
                            min([node.lineno] + [d.lineno for d in node.decorator_list])
                            - 1
                        )
                        boundaries.add(pos)
                        symbols[pos] = node.name
            except (SyntaxError, ValueError):
                pass
        cuts = sorted(boundaries)
        for a, b in zip(cuts, cuts[1:]):
            for s in range(a, b, size - overlap):
                e = min(s + size, b)
                content = "\n".join(lines[s:e])
                if content.strip():
                    result.append(Chunk(path, s + 1, e, content, symbols.get(a, "")))
                    if len(result) == MAX_CHUNKS:
                        return result
                if e == b:
                    break
    return result


def tokenize(text: str) -> list[str]:
    text = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)
    words = re.findall(r"[a-z0-9]+", text.lower())
    stop = {
        "how",
        "what",
        "where",
        "when",
        "why",
        "which",
        "is",
        "are",
        "the",
        "a",
        "an",
        "to",
        "of",
        "in",
        "does",
        "do",
        "with",
        "and",
        "it",
        "this",
    }
    tokens = []
    for word in words:
        if word in stop:
            continue
        if len(word) > 5 and word.endswith("ed"):
            word = word[:-2]
        elif len(word) > 4 and word.endswith("s"):
            word = word[:-1]
        if len(word) > 5 and word.endswith("e"):
            word = word[:-1]
        tokens.append(word)
    return tokens


class Index:
    def __init__(self, chunks: list[Chunk], dense: bool = False):
        if not chunks:
            raise ValueError("No indexable text found.")
        self.chunks = chunks
        docs = [f"{c.path} {c.symbol} {c.text}" for c in chunks]
        self.word = TfidfVectorizer(
            tokenizer=tokenize,
            token_pattern=None,
            ngram_range=(1, 2),
            sublinear_tf=True,
        )
        self.char = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            max_features=100000,
            sublinear_tf=True,
        )
        self.w = self.word.fit_transform(docs)
        self.c = self.char.fit_transform(docs)
        self.model = self.faiss = None
        if dense:
            import faiss
            from sentence_transformers import SentenceTransformer

            self.model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
            vectors = np.asarray(
                self.model.encode(docs, normalize_embeddings=True), dtype="float32"
            )
            self.faiss = faiss.IndexFlatIP(vectors.shape[1])
            self.faiss.add(vectors)

    def search(self, question: str, k: int = 5):
        if re.fullmatch(
            r"(?:what(?:'s|s| is) (?:this|it|this repo|this project|this repository)(?: about)?|overview|summarize (?:this|the) (?:repo|repository|project))[?.! ]*",
            question.strip().lower(),
        ):
            readme = [
                chunk
                for chunk in self.chunks
                if chunk.path.lower() in {"readme.md", "readme.rst", "readme.txt"}
            ]
            if readme:
                # Skip badges, navigation links and tables before the introduction.
                for chunk in readme:
                    lines = chunk.text.splitlines()
                    for offset, line in enumerate(lines):
                        if (
                            len(line.strip()) >= 24
                            and re.match(r"^[\w*]", line.strip())
                            and "<" not in line
                        ):
                            start = chunk.start + offset
                            return [(Chunk(chunk.path, start, start, line), 1.0)]
                return [(readme[0], 1.0)]
        word = (self.w @ self.word.transform([question]).T).toarray().ravel()
        char = (self.c @ self.char.transform([question]).T).toarray().ravel()
        scores = 0.65 * word + 0.35 * char
        if self.faiss is not None:
            query = np.asarray(
                self.model.encode([question], normalize_embeddings=True),
                dtype="float32",
            )
            similarities, ids = self.faiss.search(query, len(self.chunks))
            dense = np.zeros(len(self.chunks))
            dense[ids[0]] = np.clip(similarities[0], 0, 1)
            scores = 0.45 * scores + 0.55 * dense
        # Exact identifier mentions often signify code navigation intent.
        query_lower = question.lower()
        for i, chunk in enumerate(self.chunks):
            if chunk.symbol and re.search(
                r"(?<![\w])" + re.escape(chunk.symbol.lower()) + r"(?![\w])",
                query_lower,
            ):
                scores[i] += 0.12
        ordered = np.argsort(-scores, kind="stable")
        # Suppress almost-identical overlapping windows.
        selected = []
        for i in ordered:
            if scores[i] < (0.18 if self.faiss is not None else 0.035):
                continue
            c = self.chunks[i]
            if any(
                c.path == x.path
                and max(0, min(c.end, x.end) - max(c.start, x.start) + 1)
                / min(c.end - c.start + 1, x.end - x.start + 1)
                > 0.65
                for x, _ in selected
            ):
                continue
            selected.append((c, float(min(scores[i], 1.0))))
            if len(selected) >= k:
                break
        return selected


def source_dict(chunk: Chunk, score: float, slug: str, sha: str) -> dict:
    return {
        "path": chunk.path,
        "start": chunk.start,
        "end": chunk.end,
        "text": chunk.text,
        "symbol": chunk.symbol,
        "score": round(score, 4),
        "url": (
            f"https://github.com/{slug}/blob/{sha}/{quote(chunk.path, safe='/')}#L{chunk.start}-L{chunk.end}"
            if sha
            else None
        ),
    }
