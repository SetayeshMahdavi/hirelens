"""Retrieval-augmented analysis of a resume against a job description.

The default pipeline is fully local: documents are split into overlapping
chunks, indexed with TF-IDF vectors, and retrieved by cosine similarity.
No API key or network access is required. When an OpenAI-compatible
provider is configured through environment variables, retrieved chunks are
additionally passed to that model to phrase answers; retrieval and scoring
stay local and deterministic either way.
"""

import json
import math
import re
import urllib.error
import urllib.request
from collections import Counter

from django.conf import settings

TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9+#.\-]*|[\u0600-\u06FF]+", re.IGNORECASE)

STOPWORDS = {
    "the", "and", "for", "with", "you", "your", "our", "are", "will", "this",
    "that", "have", "has", "from", "into", "who", "can", "all", "any", "job",
    "work", "team", "role", "years", "year", "experience", "required",
    "requirements", "responsibilities", "ability", "strong", "good",
    "including", "using", "use", "used", "etc", "per", "within", "across",
}

# Canonical skill -> aliases found in resumes / job ads (English + Persian).
SKILL_TAXONOMY = {
    "Python": ["python", "پایتون"],
    "Django": ["django", "جنگو"],
    "Django REST Framework": ["django rest framework", "drf", "rest framework"],
    "Flask": ["flask"],
    "FastAPI": ["fastapi"],
    "REST API": ["rest api", "restful", "api design"],
    "PostgreSQL": ["postgresql", "postgres"],
    "MySQL": ["mysql"],
    "SQLite": ["sqlite"],
    "SQL": ["sql"],
    "Redis": ["redis"],
    "Celery": ["celery"],
    "Docker": ["docker", "داکر"],
    "Kubernetes": ["kubernetes", "k8s"],
    "Git": ["git"],
    "GitHub": ["github", "گیت‌هاب", "گیت هاب"],
    "Linux": ["linux", "لینوکس"],
    "HTML": ["html"],
    "CSS": ["css"],
    "JavaScript": ["javascript", "جاوااسکریپت"],
    "TypeScript": ["typescript"],
    "React": ["react"],
    "Vue": ["vue"],
    "Node.js": ["node.js", "nodejs"],
    "Machine Learning": ["machine learning", "یادگیری ماشین"],
    "Deep Learning": ["deep learning", "یادگیری عمیق"],
    "NLP": ["nlp", "natural language processing", "پردازش زبان طبیعی"],
    "RAG": ["rag", "retrieval-augmented", "retrieval augmented"],
    "LLM": ["llm", "large language model", "مدل زبانی"],
    "Prompt Engineering": ["prompt engineering"],
    "Data Analysis": ["data analysis", "تحلیل داده"],
    "Pandas": ["pandas"],
    "NumPy": ["numpy"],
    "scikit-learn": ["scikit-learn", "sklearn"],
    "TensorFlow": ["tensorflow"],
    "PyTorch": ["pytorch"],
    "Testing / QA": ["testing", "qa", "unit test", "pytest", "تست"],
    "Postman": ["postman"],
    "Agile / Scrum": ["agile", "scrum", "اسکرام"],
    "Product Management": ["product management", "product manager", "مدیر محصول", "مدیریت محصول"],
    "Business Management": ["business management", "business administration", "مدیریت کسب‌وکار", "مدیریت کسب و کار"],
    "Marketing": ["marketing", "بازاریابی"],
    "SEO": ["seo"],
    "WordPress": ["wordpress", "وردپرس"],
    "Figma": ["figma"],
    "UI/UX": ["ui/ux", "ux design", "ui design"],
    "Excel": ["excel", "اکسل"],
    "Power BI": ["power bi"],
    "Communication": ["communication", "ارتباطات"],
    "English": ["english", "انگلیسی"],
}


def _stem(token):
    for suffix in ("ing", "edly", "ed", "es", "s", "e"):
        if len(token) > 4 and token.endswith(suffix):
            return token[: -len(suffix)]
    return token


def tokenize(text):
    return [_stem(t.lower().strip(".-")) for t in TOKEN_RE.findall(text or "") if len(t) > 1]


QUERY_EXPANSIONS = {
    "database": "sql postgresql mysql sqlite",
    "missing": "required requirements skills",
    "gap": "required requirements skills",
    "experience": "built project skills",
    "salary": "compensation benefits pay",
    "remote": "remote hybrid onsite location",
}


def chunk_text(text, size=700, overlap=120):
    """Split text into overlapping, sentence-aware chunks."""
    clean = re.sub(r"\s+", " ", (text or "")).strip()
    if not clean:
        return []
    sentences = re.split(r"(?<=[.!؟?])\s+", clean)
    chunks, current = [], ""
    for sentence in sentences:
        if len(current) + len(sentence) + 1 <= size:
            current = f"{current} {sentence}".strip()
        else:
            if current:
                chunks.append(current)
            # Hard-split very long sentences.
            while len(sentence) > size:
                chunks.append(sentence[:size])
                sentence = sentence[size - overlap:]
            current = (chunks[-1][-overlap:] + " " + sentence).strip() if chunks else sentence
    if current:
        chunks.append(current)
    return chunks


class TfidfIndex:
    """Small in-memory TF-IDF index with cosine retrieval."""

    def __init__(self, documents):
        self.documents = documents
        self.tokenized = [tokenize(d) for d in documents]
        df = Counter()
        for tokens in self.tokenized:
            df.update(set(tokens))
        n = max(len(documents), 1)
        self.idf = {t: math.log((n + 1) / (c + 1)) + 1.0 for t, c in df.items()}
        self.vectors = [self._vector(tokens) for tokens in self.tokenized]

    def _vector(self, tokens):
        counts = Counter(tokens)
        vec = {t: (1 + math.log(c)) * self.idf.get(t, 1.0) for t, c in counts.items()}
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {t: v / norm for t, v in vec.items()}

    def search(self, query, top_k=4):
        qvec = self._vector(tokenize(query))
        scored = []
        for i, vec in enumerate(self.vectors):
            score = sum(qvec[t] * vec.get(t, 0.0) for t in qvec)
            if score > 0:
                scored.append((score, i))
        scored.sort(reverse=True)
        return [{"score": round(s, 4), "index": i, "text": self.documents[i]}
                for s, i in scored[:top_k]]

    def similarity(self, text_a, text_b):
        va = self._vector(tokenize(text_a))
        vb = self._vector(tokenize(text_b))
        return sum(va[t] * vb.get(t, 0.0) for t in va)


def extract_skills(text):
    lowered = f" {(text or '').lower()} "
    found = []
    for skill, aliases in SKILL_TAXONOMY.items():
        for alias in aliases:
            pattern = r"(?<![a-z0-9])" + re.escape(alias.lower()) + r"(?![a-z0-9])"
            if re.search(pattern, lowered):
                found.append(skill)
                break
    return found


def top_keywords(text, limit=14):
    counts = Counter(t for t in tokenize(text) if t not in STOPWORDS and len(t) > 2)
    return [word for word, _ in counts.most_common(limit)]


def _suggestions(missing, matched, score):
    tips = []
    for skill in missing[:5]:
        tips.append(
            f"Add evidence for {skill}: a project, course, or measurable result. "
            f"If you have used it, name it explicitly so it can be matched."
        )
    if matched:
        tips.append(
            "Mirror the job ad's wording for your strongest matches "
            f"({', '.join(matched[:4])}) in your summary and project bullets."
        )
    tips.append("Quantify impact in each bullet (users, speed, accuracy, time saved) instead of listing duties.")
    if score < 50:
        tips.append("This role is a stretch on current evidence; consider adding a small portfolio project that covers the top missing skills.")
    elif score >= 75:
        tips.append("Strong alignment. Prepare two STAR stories that prove your top matched skills.")
    return tips


def _interview_questions(matched, missing):
    questions = []
    for skill in matched[:3]:
        questions.append(f"Tell me about a project where you used {skill}. What was hard, and how did you solve it?")
    for skill in missing[:3]:
        questions.append(f"This role uses {skill}. How would you get productive with it in your first month?")
    questions += [
        "Walk me through the project you are most proud of, end to end.",
        "How do you debug a problem you have never seen before?",
        "Why this role, and what would you want to learn here in year one?",
    ]
    return questions


def analyze(resume_text, job_text):
    resume_chunks = chunk_text(resume_text)
    job_chunks = chunk_text(job_text)
    index = TfidfIndex(resume_chunks + job_chunks)
    semantic = index.similarity(resume_text, job_text)

    job_skills = extract_skills(job_text)
    resume_skills = extract_skills(resume_text)
    matched = [s for s in job_skills if s in resume_skills]
    missing = [s for s in job_skills if s not in resume_skills]
    extra = [s for s in resume_skills if s not in job_skills]
    coverage = len(matched) / len(job_skills) if job_skills else 0.0

    job_keywords = top_keywords(job_text)
    resume_tokens = set(tokenize(resume_text))
    keyword_overlap = (
        sum(1 for k in job_keywords if k in resume_tokens) / len(job_keywords)
        if job_keywords else 0.0
    )

    score = round(100 * (0.60 * coverage + 0.25 * min(semantic * 1.6, 1.0) + 0.15 * keyword_overlap))
    score = max(0, min(100, score))
    verdict = (
        "Excellent match" if score >= 80 else
        "Strong match" if score >= 65 else
        "Moderate match" if score >= 45 else
        "Weak match — gaps to close"
    )

    # Evidence: for each matched skill, retrieve the best resume chunk.
    resume_index = TfidfIndex(resume_chunks) if resume_chunks else None
    evidence = []
    if resume_index:
        for skill in matched[:6]:
            hits = resume_index.search(skill, top_k=1)
            if hits:
                evidence.append({"skill": skill, "quote": hits[0]["text"][:320],
                                 "score": hits[0]["score"], "source": "resume"})

    return {
        "score": score,
        "verdict": verdict,
        "skill_coverage": round(coverage * 100),
        "semantic_similarity": round(semantic * 100),
        "keyword_overlap": round(keyword_overlap * 100),
        "matched_skills": matched,
        "missing_skills": missing,
        "extra_skills": extra,
        "job_keywords": job_keywords,
        "evidence": evidence,
        "suggestions": _suggestions(missing, matched, score),
        "interview_questions": _interview_questions(matched, missing),
        "chunk_counts": {"resume": len(resume_chunks), "job": len(job_chunks)},
    }


def retrieve(resume_text, job_text, question, top_k=4):
    labelled = ([("resume", c) for c in chunk_text(resume_text)] +
                [("job", c) for c in chunk_text(job_text)])
    if not labelled:
        return []
    index = TfidfIndex([c for _, c in labelled])
    expanded = question + " " + " ".join(
        QUERY_EXPANSIONS[w] for w in tokenize(question) if w in QUERY_EXPANSIONS
    )
    return [{"source": labelled[h["index"]][0], "text": h["text"], "score": h["score"]}
            for h in index.search(expanded, top_k=top_k)]


def _llm_answer(question, chunks):
    context = "\n\n".join(f"[{i + 1}] ({c['source']}) {c['text']}" for i, c in enumerate(chunks))
    payload = {
        "model": settings.LLM_MODEL,
        "messages": [
            {"role": "system", "content": "Answer only from the provided resume/job context. Cite sources like [1]. If the context does not say, say so."},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
        ],
        "temperature": 0.2,
    }
    request = urllib.request.Request(
        f"{settings.LLM_BASE_URL}/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {settings.LLM_API_KEY}"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        data = json.loads(response.read().decode())
    return data["choices"][0]["message"]["content"].strip()


def answer_question(resume_text, job_text, question):
    chunks = retrieve(resume_text, job_text, question)
    if not chunks:
        return {"answer": "I could not find anything relevant in the resume or job description for that question.",
                "citations": [], "mode": "local"}
    if settings.LLM_API_KEY:
        try:
            return {"answer": _llm_answer(question, chunks), "citations": chunks, "mode": "llm"}
        except (urllib.error.URLError, KeyError, IndexError, ValueError, TimeoutError):
            pass  # Fall back to local extractive answering.
    lines = ["Based on the retrieved passages:"]
    for i, chunk in enumerate(chunks, 1):
        lines.append(f"[{i}] ({chunk['source']}) {chunk['text'][:280]}")
    return {"answer": "\n".join(lines), "citations": chunks, "mode": "local"}
