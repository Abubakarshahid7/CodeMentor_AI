"""Load Python-learning notes and uploaded PDF, TXT, Markdown or DOCX files."""
from dataclasses import dataclass
from pathlib import Path
from io import BytesIO
import re

from langchain_text_splitters import RecursiveCharacterTextSplitter

BASE = Path(__file__).resolve().parent
SUPPORTED = {".txt", ".md", ".pdf", ".docx"}
MAX_BYTES = 10 * 1024 * 1024

@dataclass
class Chunk:
    source: str
    section: str
    text: str
    chunk_id: str

def read_pages(name, raw):
    """Return (section/page, text). Never execute uploaded code."""
    suffix = Path(name).suffix.lower()
    if suffix not in SUPPORTED:
        raise ValueError("Unsupported file type.")
    if len(raw) > MAX_BYTES:
        raise ValueError("File is too large (10 MB limit).")
    if suffix == ".pdf":
        from pypdf import PdfReader
        return [(f"Page {i+1}", p.extract_text() or "")
                for i, p in enumerate(PdfReader(BytesIO(raw)).pages)]
    if suffix == ".docx":
        from docx import Document
        return [("Document", "\n".join(p.text for p in Document(BytesIO(raw)).paragraphs))]
    text = raw.decode("utf-8-sig", errors="replace")
    if suffix == ".md":
        sections = re.split(r"(?m)^##\s+", text)
        result = []
        for section in sections[1:]:
            title, _, body = section.partition("\n")
            result.append((title.strip(), body))
        if result:
            return result
    return [("Document", text)]

def load_documents(files, chunk_size=650, overlap=100):
    """Clean and split text using LangChain; retain source and section metadata."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks, errors = [], []
    for name, raw in files:
        try:
            pages = read_pages(name, raw)
            total = 0
            for section, text in pages:
                text = re.sub(r"[ \t]+", " ", text).strip()
                text = re.sub(r"\n{3,}", "\n\n", text)
                for part in splitter.split_text(text):
                    if part.strip():
                        total += 1
                        chunks.append(Chunk(name, section, part, f"{name}:{total}"))
            if total == 0:
                errors.append(f"{name}: no extractable text (OCR is not included).")
        except Exception as exc:
            errors.append(f"{name}: {exc}")
    return chunks, errors

def demo_files():
    return [(p.name, p.read_bytes()) for p in sorted((BASE / "knowledge_base").glob("*.md"))]
