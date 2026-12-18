"""CV upload validation, text extraction (PDF / DOCX / TXT) and a rule-based profile.

Files are parsed from memory and never saved. The rule-based profile is the fallback when
the base-model extraction is disabled or fails; the candidate reviews both before starting.
"""
from __future__ import annotations

import io
import re
import zipfile
from typing import Any

ALLOWED_EXTENSIONS = (".pdf", ".docx", ".txt")


class CVParseError(ValueError):
    """Raised with a message that is safe to show to the user."""


def validate_and_extract(filename: str, data: bytes, *, max_mb: float, max_chars: int) -> str:
    name = (filename or "").lower().strip()
    ext = next((e for e in ALLOWED_EXTENSIONS if name.endswith(e)), None)
    if ext is None:
        raise CVParseError("Unsupported file type. Upload a PDF, DOCX or TXT file.")
    if not data:
        raise CVParseError("The uploaded file is empty.")
    if len(data) > max_mb * 1024 * 1024:
        raise CVParseError(f"The file is larger than {max_mb:g} MB.")
    if ext == ".pdf":
        text = _pdf_text(data)
    elif ext == ".docx":
        text = _docx_text(data)
    else:
        text = _txt_text(data)
    text = normalize_text(text)
    if len(re.sub(r"\W", "", text)) < 30:
        raise CVParseError("No readable text was found in the CV. If it is a scanned PDF, "
                           "upload a text-based PDF, DOCX or TXT version instead.")
    return text[:max_chars]


def _pdf_text(data: bytes) -> str:
    if not data.startswith(b"%PDF-"):
        raise CVParseError("The file is not a valid PDF.")
    try:
        import pdfplumber
        with pdfplumber.open(io.BytesIO(data)) as pdf:
            if len(pdf.pages) > 30:
                raise CVParseError("The PDF has more than 30 pages; a CV is expected.")
            return "\n".join((p.extract_text() or "") for p in pdf.pages)
    except CVParseError:
        raise
    except Exception as e:  # corrupt / encrypted PDFs
        raise CVParseError("The PDF could not be read (it may be corrupt or password-protected).") from e


def _docx_text(data: bytes) -> str:
    if not data.startswith(b"PK\x03\x04"):
        raise CVParseError("The file is not a valid DOCX document.")
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            if "word/document.xml" not in z.namelist():
                raise CVParseError("The file is not a valid DOCX document.")
            if sum(i.file_size for i in z.infolist()) > 200 * 1024 * 1024:
                raise CVParseError("The DOCX file is too large when unpacked.")
        import docx
        doc = docx.Document(io.BytesIO(data))
        parts = [p.text for p in doc.paragraphs]
        for table in doc.tables:
            for row in table.rows:
                parts.append(" | ".join(c.text for c in row.cells))
        return "\n".join(parts)
    except CVParseError:
        raise
    except Exception as e:
        raise CVParseError("The DOCX file could not be read.") from e


def _txt_text(data: bytes) -> str:
    if b"\x00" in data[:4096]:
        raise CVParseError("The TXT file looks binary, not text.")
    for enc in ("utf-8-sig", "cp1256", "latin-1"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    raise CVParseError("The TXT file encoding is not supported.")  # pragma: no cover


def normalize_text(text: str) -> str:
    text = text.replace("\r", "\n").replace(" ", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    return text.strip()


# ------------------------------------------------------------------------ rule profile
# A vocabulary used only by the rule-based fallback. Matching is whole-word and
# case-insensitive; nothing is added that does not appear in the CV text.
SKILL_VOCAB = [
    "Python", "Java", "JavaScript", "TypeScript", "C", "C++", "C#", "Go", "Rust", "Kotlin", "Swift",
    "PHP", "Ruby", "R", "MATLAB", "Scala", "Dart", "SQL", "NoSQL", "Bash", "Linux",
    "HTML", "CSS", "React", "Angular", "Vue", "Next.js", "Node.js", "Express", "Django", "Flask",
    "FastAPI", "Spring", "Spring Boot", ".NET", "ASP.NET", "Laravel", "Flutter", "React Native",
    "PostgreSQL", "MySQL", "SQLite", "MongoDB", "Redis", "Elasticsearch", "Oracle", "SQL Server",
    "Kafka", "RabbitMQ", "Spark", "Hadoop", "Airflow", "dbt", "Snowflake", "BigQuery",
    "Pandas", "NumPy", "SciPy", "Scikit-learn", "TensorFlow", "Keras", "PyTorch", "OpenCV",
    "Hugging Face", "Transformers", "LangChain", "NLP", "Computer Vision", "Deep Learning",
    "Machine Learning", "LLM", "RAG", "Statistics", "Data Analysis", "Data Visualization",
    "Power BI", "Tableau", "Excel", "Looker", "Matplotlib", "Seaborn", "Plotly",
    "Docker", "Kubernetes", "Helm", "Terraform", "Ansible", "Jenkins", "GitHub Actions", "CI/CD",
    "Git", "AWS", "Azure", "GCP", "Firebase", "Nginx", "Microservices", "REST", "GraphQL", "gRPC",
    "System Design", "Data Structures", "Algorithms", "OOP", "Design Patterns", "Unit Testing",
    "Selenium", "Cypress", "Jest", "PyTest", "JUnit", "Agile", "Scrum", "Jira",
    "Networking", "Cybersecurity", "Operating Systems", "Embedded Systems", "Figma",
]
_HEADING_SKILLS = re.compile(r"^\s*(technical\s+)?skills?|^\s*(المهارات|مهارات)", re.I)
_HEADING_PROJECTS = re.compile(r"^\s*(personal\s+|academic\s+|selected\s+)?projects?\b|^\s*(المشاريع|مشاريع)", re.I)
_ANY_HEADING = re.compile(
    r"^\s*(education|experience|work experience|employment|skills?|technical skills|projects?|"
    r"certifications?|courses?|languages?|summary|profile|objective|awards?|interests|references|"
    r"volunteer|activities|التعليم|الخبرات|الخبرة|المهارات|المشاريع|الشهادات|اللغات|نبذة)\b\s*:?\s*$", re.I)
_CONTACT = re.compile(r"@|https?://|www\.|\+?\d[\d\s\-()]{7,}")


def _find_skills(text: str) -> list[str]:
    found = []
    for skill in SKILL_VOCAB:
        pat = r"(?<![\w+#.])" + re.escape(skill) + r"(?![\w+#])"
        if re.search(pat, text, flags=re.I) and skill not in found:
            found.append(skill)
    # one-letter languages are too ambiguous without a skills section
    return [s for s in found if len(s) > 1 or re.search(r"(skills|languages)[^\n]*\b" + re.escape(s) + r"\b", text, re.I)]


def _section(lines: list[str], heading: re.Pattern) -> list[str]:
    out, inside = [], False
    for line in lines:
        if heading.search(line) and len(line) < 60:
            inside = True
            rest = re.split(r":", line, 1)
            if len(rest) == 2 and rest[1].strip():
                out.append(rest[1].strip())
            continue
        if inside and _ANY_HEADING.match(line):
            break
        if inside and line.strip():
            out.append(line.strip())
    return out


def rule_profile(text: str) -> dict[str, Any]:
    lines = [l.strip() for l in text.split("\n")]
    name = None
    for line in lines[:5]:
        words = line.split()
        if 1 < len(words) <= 5 and not _CONTACT.search(line) and not re.search(r"\d", line) \
                and not _ANY_HEADING.match(line):
            name = line
            break

    skills = _find_skills(text)
    for line in _section(lines, _HEADING_SKILLS):
        for part in re.split(r"[,;|•·/]| - ", line):
            part = part.strip(" -*•\t:")
            if 1 < len(part) <= 30 and not any(part.lower() == s.lower() for s in skills):
                skills.append(part)

    projects = []
    for line in _section(lines, _HEADING_PROJECTS):
        title = re.split(r"\s[-–—|:]\s|:\s", line.strip(" -*•\t"), 1)[0].strip()
        if 3 <= len(title) <= 70 and not _CONTACT.search(title) and len(title.split()) <= 8:
            projects.append(title)
    years = None
    m = re.search(r"(\d{1,2})\+?\s*(years?|yrs?|سنوات|سنين|سنة)", text, re.I)
    if m:
        years = int(m.group(1))
    return {"candidate_name": name, "skills": skills[:20], "projects": projects[:8],
            "experience_years": years, "summary": None}
