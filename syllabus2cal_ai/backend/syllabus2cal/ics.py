from __future__ import annotations
from dataclasses import dataclass
from typing import List
from datetime import datetime, timedelta, date
import uuid

@dataclass
class ICSItem:
    title: str
    date: str  # YYYY-MM-DD
    type: str
    evidence: str = ""

def _to_ics_date(d: date) -> str:
    return d.strftime("%Y%m%d")

def make_ics(course_name: str, items: List[ICSItem]) -> str:
    now_utc = datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
    lines = [
        "BEGIN:VCALENDAR",
        "VERSION:2.0",
        "PRODID:-//Syllabus2CalAI//EN",
        "CALSCALE:GREGORIAN",
        "METHOD:PUBLISH",
    ]
    for it in items:
        d = datetime.strptime(it.date, "%Y-%m-%d").date()
        uid = str(uuid.uuid4())
        summary = f"{course_name}: {it.title}"
        desc = f"Type: {it.type}\\nEvidence: {it.evidence}".replace("\n", "\\n")
        lines.extend([
            "BEGIN:VEVENT",
            f"UID:{uid}",
            f"DTSTAMP:{now_utc}",
            f"DTSTART;VALUE=DATE:{_to_ics_date(d)}",
            f"DTEND;VALUE=DATE:{_to_ics_date(d + timedelta(days=1))}",
            f"SUMMARY:{summary}",
            f"DESCRIPTION:{desc}",
            "END:VEVENT",
        ])
    lines.append("END:VCALENDAR")
    return "\r\n".join(lines) + "\r\n"
