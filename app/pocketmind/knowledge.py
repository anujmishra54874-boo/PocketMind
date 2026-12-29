"""The agent's library: your files, cut into pieces and searchable (BM25).

Only files inside the knowledge and inbox folders can be read or changed.
"""
from __future__ import annotations

import html
import io
import math
import re
import threading
import zipfile
from collections import Counter
from pathlib import Path
from xml.etree import ElementTree

from .config import read_json, write_json
from .textutil import search_terms, sentences

TEXT_TYPES = {
    ".txt", ".md", ".markdown", ".csv", ".tsv", ".json", ".log", ".py", ".js", ".ts", ".html", ".htm",
    ".xml", ".ini", ".cfg", ".yaml", ".yml", ".rst", ".tex", ".srt", ".c", ".cpp", ".java", ".css", ".sql",
}
SUPPORTED = TEXT_TYPES | {".pdf", ".docx"}
MAX_BYTES = 20 * 1024 * 1024
MAX_CHARS = 1_500_000


class UnreadableFile(Exception):
    pass


def _decode(raw: bytes) -> str:
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return raw.decode("utf-16", errors="replace")
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("cp1252", errors="replace")


def _docx_text(path: Path) -> str:
    with zipfile.ZipFile(path) as archive:
        info = archive.getinfo("word/document.xml")
        if info.file_size > 40 * 1024 * 1024:
            raise UnreadableFile("the document is too large")
        root = ElementTree.fromstring(archive.read(info))
    space = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    paragraphs = []
    for paragraph in root.iter(space + "p"):
        parts = []
        for node in paragraph.iter():
            if node.tag == space + "t":
                parts.append(node.text or "")
            elif node.tag in (space + "tab", space + "br"):
                parts.append(" ")
        paragraphs.append("".join(parts))
    return "\n".join(paragraphs)


def _pdf_text(path: Path) -> str:
    try:
        from pypdf import PdfReader
    except ImportError as error:
        raise UnreadableFile("PDF support needs the pypdf package") from error
    reader = PdfReader(io.BytesIO(path.read_bytes()))
    pages, size = [], 0
    for page in reader.pages[:600]:
        text = page.extract_text() or ""
        pages.append(text)
        size += len(text)
        if size > MAX_CHARS:
            break
    return "\n\n".join(pages)


def extract_text(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED:
        raise UnreadableFile("this file type is not supported")
    if path.stat().st_size > MAX_BYTES:
        raise UnreadableFile("the file is larger than 20 MB")
    try:
        if suffix == ".pdf":
            text = _pdf_text(path)
        elif suffix == ".docx":
            text = _docx_text(path)
        else:
            text = _decode(path.read_bytes())
    except UnreadableFile:
        raise
    except Exception as error:  # damaged or password-protected files
        raise UnreadableFile(f"could not read it ({type(error).__name__})") from error
    if suffix in (".html", ".htm"):
        text = re.sub(r"(?is)<(script|style)\b.*?</\1>", " ", text)
        text = html.unescape(re.sub(r"(?s)<[^>]+>", " ", text))
    return text[:MAX_CHARS]


def chunk(text: str, size: int = 140, overlap: int = 30, table: bool = False) -> list[str]:
    """Pieces of roughly `size` words that follow paragraph and sentence breaks."""
    if table:  # keep the header row with every piece of a CSV file
        rows = [r for r in text.splitlines() if r.strip()]
        if not rows:
            return []
        header, body = rows[0], rows[1:] or []
        return ["\n".join([header] + body[i : i + 25]) for i in range(0, max(1, len(body)), 25)]
    units = []
    for paragraph in re.split(r"\n\s*\n", text):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        if len(paragraph.split()) <= size:
            units.append(paragraph)
            continue
        for sentence in sentences(paragraph):
            tokens = sentence.split()
            units.extend(" ".join(tokens[i : i + size]) for i in range(0, len(tokens), size))
    pieces, current, count = [], [], 0
    for unit in units:
        length = len(unit.split())
        if current and count + length > size:
            pieces.append("\n".join(current))
            tail = current[-1]
            current, count = ([tail], len(tail.split())) if len(tail.split()) <= overlap else ([], 0)
        current.append(unit)
        count += length
    if current:
        pieces.append("\n".join(current))
    return pieces


class Knowledge:
    def __init__(self, root: Path, folders: list[Path], index_path: Path):
        self.root = Path(root).resolve()
        self.folders = [Path(f) for f in folders]
        self.index_path = Path(index_path)
        self.lock = threading.RLock()
        self.index: dict = read_json(self.index_path, {})
        self._search_cache = None
        for folder in self.folders:
            folder.mkdir(parents=True, exist_ok=True)

    # ---- paths ----------------------------------------------------------
    def _relative(self, path: Path) -> str:
        return path.resolve().relative_to(self.root).as_posix()

    def _inside(self, path: Path) -> bool:
        resolved = path.resolve()
        return any(resolved.is_relative_to(f.resolve()) for f in self.folders)

    def _files_on_disk(self) -> dict[str, Path]:
        found = {}
        for folder in self.folders:
            for path in sorted(folder.rglob("*")):
                if path.is_file() and not path.name.startswith(".") and self._inside(path):
                    if path.suffix.lower() in SUPPORTED:
                        found[self._relative(path)] = path
        return found

    def resolve(self, name: str) -> str | None:
        """Turn what a person typed into a known file, never leaving the folders."""
        name = (name or "").strip().strip("\"'").replace("\\", "/")
        with self.lock:
            if name in self.index:
                return name
            matches = [n for n in self.index if Path(n).name.lower() == name.lower()]
            if not matches:
                matches = [n for n in self.index if Path(n).stem.lower() == name.lower()]
            return matches[0] if matches else None

    # ---- indexing -------------------------------------------------------
    def refresh(self) -> dict:
        changes = {"added": [], "updated": [], "removed": [], "failed": {}}
        with self.lock:
            disk = self._files_on_disk()
            for name in list(self.index):
                if name not in disk:
                    del self.index[name]
                    changes["removed"].append(name)
            for name, path in disk.items():
                try:
                    stat = path.stat()
                except OSError:
                    continue
                entry = self.index.get(name)
                if entry and entry["size"] == stat.st_size and entry["mtime"] == int(stat.st_mtime):
                    continue
                record = {"size": stat.st_size, "mtime": int(stat.st_mtime), "chunks": [], "error": ""}
                try:
                    text = extract_text(path)
                    record["chunks"] = chunk(text, table=path.suffix.lower() in (".csv", ".tsv"))
                    if not record["chunks"]:
                        record["error"] = "no readable text found"
                except (UnreadableFile, OSError) as error:
                    record["error"] = str(error)
                    changes["failed"][name] = str(error)
                changes["updated" if entry else "added"].append(name)
                self.index[name] = record
            if changes["added"] or changes["updated"] or changes["removed"]:
                write_json(self.index_path, self.index)
                self._search_cache = None
        return changes

    # ---- searching -------------------------------------------------------
    def _prepare(self):
        if self._search_cache is None:
            documents, frequency = [], Counter()
            for name, record in self.index.items():
                for text in record["chunks"]:
                    bag = Counter(search_terms(text + " " + Path(name).stem.replace("_", " ")))
                    documents.append((name, text, bag, sum(bag.values())))
                    frequency.update(bag.keys())
            average = sum(d[3] for d in documents) / len(documents) if documents else 1.0
            self._search_cache = (documents, frequency, average)
        return self._search_cache

    def search(self, query: str, limit: int = 4) -> list[dict]:
        terms = list(dict.fromkeys(search_terms(query)))
        if not terms:
            return []
        with self.lock:
            documents, frequency, average = self._prepare()
        total, results = len(documents), []
        for name, text, bag, length in documents:
            score, matched = 0.0, 0
            for term in terms:
                count = bag.get(term, 0)
                if count:
                    matched += 1
                    weight = math.log(1 + (total - frequency[term] + 0.5) / (frequency[term] + 0.5))
                    score += weight * count * 2.5 / (count + 1.5 * (0.25 + 0.75 * length / average))
            if matched:
                results.append({"file": name, "text": text, "score": round(score, 3),
                                "coverage": round(matched / len(terms), 3)})
        results.sort(key=lambda r: (-r["coverage"], -r["score"]))
        return results[:limit]

    # ---- files --------------------------------------------------------------
    def files(self) -> list[dict]:
        with self.lock:
            return [
                {"name": name, "size": r["size"], "pieces": len(r["chunks"]), "error": r["error"],
                 "modified": r["mtime"]}
                for name, r in sorted(self.index.items())
            ]

    def text(self, name: str) -> str:
        known = self.resolve(name)
        if known is None:
            raise UnreadableFile("I do not have a file with that name")
        path = self.root / known
        if not self._inside(path) or not path.is_file():
            raise UnreadableFile("that file is not available")
        return extract_text(path)

    def documents(self) -> list[str]:
        """Every chunk, used as reading material for pretraining."""
        with self.lock:
            return [text for record in self.index.values() for text in record["chunks"]]

    def document_items(self) -> list[dict]:
        with self.lock:
            return [{"title": Path(name).name, "text": " ".join(record["chunks"])[:20000]}
                    for name, record in self.index.items() if record["chunks"]]

    def add_file(self, filename: str, data: bytes, folder: int = 0) -> str:
        """Store an uploaded file without ever overwriting an existing one."""
        base = Path(filename.replace("\\", "/")).name
        base = re.sub(r"[^\w. \-()\u0900-\u097f]", "_", base).strip(". ") or "file.txt"
        if Path(base).suffix.lower() not in SUPPORTED:
            raise UnreadableFile("this file type is not supported")
        if len(data) > MAX_BYTES:
            raise UnreadableFile("the file is larger than 20 MB")
        stem, suffix = Path(base).stem[:80], Path(base).suffix
        target, number = self.folders[folder] / f"{stem}{suffix}", 1
        while target.exists():
            number += 1
            target = self.folders[folder] / f"{stem} ({number}){suffix}"
        target.write_bytes(data)
        self.refresh()
        return self._relative(target)

    def delete(self, name: str) -> bool:
        known = self.resolve(name)
        if known is None:
            return False
        path = self.root / known
        if not self._inside(path) or not path.is_file():
            return False
        path.unlink()
        self.refresh()
        return True
