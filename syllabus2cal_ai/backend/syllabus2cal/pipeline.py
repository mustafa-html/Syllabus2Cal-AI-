from __future__ import annotations
from dataclasses import dataclass
from typing import List, Optional, Tuple
import re
from datetime import datetime, timedelta, date

import pdfplumber
import dateparser
from rapidfuzz import fuzz

from .llm import LLMClient, LLMConfig

KEYWORDS = [
    "due", "deadline", "assignment", "quiz", "midterm", "final", "exam", "test",
    "project", "lab", "presentation", "report", "deliverable"
]
KEYWORDS_REGEX = re.compile(r"\b(" + "|".join(KEYWORDS) + r")\b", re.IGNORECASE)

MONTHS_REGEX = r"(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t)?(?:ember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
DATE_LIKE_REGEX = re.compile(
    rf"(\b{MONTHS_REGEX}\b\s+\d{{1,2}}(?:,\s*\d{{4}})?|\b\d{{1,2}}\s+\b{MONTHS_REGEX}\b(?:\s+\d{{4}})?|\b\d{{4}}-\d{{2}}-\d{{2}}\b|\b\d{{1,2}}/\d{{1,2}}(?:/\d{{2,4}})?\b)",
    re.IGNORECASE
)
BAD_PHRASES = re.compile(r"\b(for example|suppose|example)\b", re.IGNORECASE)

SECTION_HINTS = [
    "assessment", "grading", "evaluation", "schedule", "important dates", "course schedule",
    "assignments", "exams", "tests"
]

@dataclass
class Event:
    title: str
    date: str  # YYYY-MM-DD
    type: str
    confidence: float
    evidence: str
    verified: bool

def extract_text_from_pdf(path: str) -> str:
    chunks = []
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            t = page.extract_text() or ""
            if t.strip():
                chunks.append(t)
    return "\n".join(chunks)

def normalize_year(d: date) -> date:
    today = datetime.now().date()
    if d < today - timedelta(days=30):
        return date(d.year + 1, d.month, d.day)
    return d

def parse_date_from_text(txt: str) -> Optional[date]:
    # Extract just the date-like substring first (e.g., "Feb 15 2026")
    m = DATE_LIKE_REGEX.search(txt)
    if not m:
        return None

    date_str = m.group(0)

    dt = dateparser.parse(
        date_str,
        settings={"PREFER_DATES_FROM": "future", "RETURN_AS_TIMEZONE_AWARE": False}
    )
    if not dt:
        return None
    return normalize_year(dt.date())


def split_sections(text: str) -> List[Tuple[str, str]]:
    # Best-effort section splitter: returns list of (section_title_guess, section_text).
    lines = [l.rstrip() for l in text.splitlines()]
    sections: List[Tuple[str, List[str]]] = []
    cur_title = "document"
    cur: List[str] = []
    for line in lines:
        if len(line.strip()) >= 4 and line.strip().isupper():
            if cur:
                sections.append((cur_title, cur))
            cur_title = line.strip()
            cur = []
        else:
            cur.append(line)
    if cur:
        sections.append((cur_title, cur))

    out: List[Tuple[str,str]] = []
    for title, buf in sections:
        out.append((title, "\n".join(buf).strip()))
    return out

def retrieve_relevant_chunks(text: str, max_chunks: int = 4) -> List[str]:
    # Lightweight retriever: prioritize sections with hint words.
    secs = split_sections(text)
    scored = []
    for title, body in secs:
        blob = (title + "\n" + body).lower()
        score = 0.0
        for h in SECTION_HINTS:
            if h in blob:
                score += 2.0
        score += len(KEYWORDS_REGEX.findall(blob)) * 0.2
        scored.append((score, title, body))
    scored.sort(key=lambda x: x[0], reverse=True)
    chunks = []
    for score, title, body in scored[:max_chunks]:
        if body.strip():
            chunks.append(f"{title}\n{body}".strip())
    if not chunks:
        chunks = [text[:4000]]
    return chunks

def infer_type(line: str) -> str:
    ll = line.lower()
    if "final" in ll:
        return "final"
    if "midterm" in ll:
        return "midterm"
    if "quiz" in ll:
        return "quiz"
    if "exam" in ll or "test" in ll:
        return "exam"
    if "lab" in ll:
        return "lab"
    if "project" in ll:
        return "project"
    if "presentation" in ll:
        return "presentation"
    if "report" in ll:
        return "report"
    if "assignment" in ll:
        return "assignment"
    return "deadline"

def clean_title(line: str) -> str:
    cleaned = re.sub(r"\s+", " ", line).strip()
    if len(cleaned) > 90:
        cleaned = cleaned[:87].rstrip() + "..."
    return cleaned

def rules_extract_candidates(text: str) -> List[Event]:
    events: List[Event] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if BAD_PHRASES.search(line):
            continue
        if KEYWORDS_REGEX.search(line) and DATE_LIKE_REGEX.search(line):
            d = parse_date_from_text(line)
            if not d:
                continue
            events.append(Event(
                title=clean_title(line),
                date=d.isoformat(),
                type=infer_type(line),
                confidence=0.55,
                evidence=line[:220],
                verified=False
            ))
    # de-dupe
    dedup: List[Event] = []
    for e in sorted(events, key=lambda x: x.date):
        if any(e.date == o.date and fuzz.ratio(e.title, o.title) > 92 for o in dedup):
            continue
        dedup.append(e)
    return dedup

def verify_event(event: Event, full_text: str) -> Event:
    d = datetime.strptime(event.date, "%Y-%m-%d").date()
    date_variants = [
        d.strftime("%b %d"), d.strftime("%B %d"),
        d.strftime("%d %b"), d.strftime("%d %B"),
        d.isoformat(),
        d.strftime("%m/%d"), d.strftime("%m/%d/%Y"),
    ]
    best_snip = ""
    ok = False
    for line in full_text.splitlines():
        l = line.strip()
        if not l:
            continue
        if any(v.lower() in l.lower() for v in date_variants):
            if KEYWORDS_REGEX.search(l) or fuzz.partial_ratio(event.title, l) > 80:
                best_snip = l[:240]
                ok = True
                break

    if not ok and event.evidence and event.evidence.lower() in full_text.lower():
        best_snip = event.evidence[:240]
        ok = True

    event.verified = ok
    event.evidence = best_snip or event.evidence
    event.confidence = min(0.95, event.confidence + (0.30 if ok else 0.0))
    return event

def merge_events(primary: List[Event], secondary: List[Event]) -> List[Event]:
    out: List[Event] = []
    for e in primary + secondary:
        placed = False
        for i, o in enumerate(out):
            if e.date == o.date and fuzz.ratio(e.title, o.title) > 90:
                better = e
                if (o.verified and not e.verified) or (o.confidence > e.confidence):
                    better = o
                out[i] = better
                placed = True
                break
        if not placed:
            out.append(e)
    out.sort(key=lambda x: x.date)
    return out

LLM_SYSTEM = "You extract course deadlines from course outlines. Return ONLY JSON."

LLM_SCHEMA = {
  "type": "object",
  "properties": {
    "events": {
      "type": "array",
      "items": {
        "type": "object",
        "properties": {
          "title": {"type": "string"},
          "type": {"type": "string"},
          "date": {"type": "string"},
          "confidence": {"type": "number", "minimum": 0, "maximum": 1},
          "evidence": {"type": "string"}
        },
        "required": ["title", "type", "date", "confidence", "evidence"]
      }
    }
  },
  "required": ["events"]
}

def llm_extract(text_chunk: str, llm: LLMClient) -> List[Event]:
    prompt = (
        "Extract ONLY real deadline events (assignments/quizzes/exams/projects) from this course outline chunk. "
        "Ignore examples and policies unless they define a real due date. "
        "Return JSON with shape: {\"events\": [{\"title\",\"type\",\"date\",\"confidence\",\"evidence\"}]}. "
        "Dates must be ISO YYYY-MM-DD.\n\nCHUNK:\n" + text_chunk
    )
    data = llm.chat_json(system=LLM_SYSTEM, user=prompt, json_schema=LLM_SCHEMA)
    events: List[Event] = []
    for it in data.get("events", []):
        try:
            datetime.strptime(it["date"], "%Y-%m-%d")
        except Exception:
            continue
        events.append(Event(
            title=str(it["title"]).strip()[:120],
            date=it["date"],
            type=str(it.get("type","deadline")).strip().lower(),
            confidence=float(it.get("confidence", 0.6)),
            evidence=str(it.get("evidence",""))[:240],
            verified=False
        ))
    return events

def extract_events(full_text: str, llm_config: Optional[LLMConfig] = None) -> List[Event]:
    chunks = retrieve_relevant_chunks(full_text, max_chunks=4)
    rules = rules_extract_candidates(full_text)

    llm_events: List[Event] = []
    if llm_config and llm_config.mode != "mock":
        llm = LLMClient(llm_config)
        for ch in chunks:
            llm_events.extend(llm_extract(ch[:6000], llm))

    merged = merge_events(rules, llm_events)
    verified = [verify_event(e, full_text) for e in merged]
    final = [e for e in verified if e.verified or e.confidence >= 0.70]
    final.sort(key=lambda x: x.date)
    return final
