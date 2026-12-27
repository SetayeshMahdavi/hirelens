"""Text extraction for uploaded resumes / job descriptions (PDF and TXT)."""

import io

from pypdf import PdfReader

MAX_CHARS = 60_000


def extract_text(uploaded_file):
    name = (uploaded_file.name or "").lower()
    raw = uploaded_file.read()
    if name.endswith(".pdf"):
        reader = PdfReader(io.BytesIO(raw))
        text = "\n".join((page.extract_text() or "") for page in reader.pages)
    elif name.endswith((".txt", ".md")):
        text = raw.decode("utf-8", errors="ignore")
    else:
        raise ValueError("Only PDF, TXT, or MD files are supported.")
    text = text.strip()
    if not text:
        raise ValueError("No readable text was found in that file.")
    return text[:MAX_CHARS]
