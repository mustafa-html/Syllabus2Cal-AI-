from __future__ import annotations
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import HTMLResponse, Response
from fastapi.templating import Jinja2Templates
from fastapi.requests import Request
from pydantic import BaseModel
from typing import List, Optional
import tempfile, os

from syllabus2cal.pipeline import extract_events, extract_text_from_pdf
from syllabus2cal.llm import LLMConfig
from syllabus2cal.ics import make_ics, ICSItem

app = FastAPI()
templates = Jinja2Templates(directory="templates")

class ExtractItem(BaseModel):
    title: str
    date: str
    type: str
    confidence: float = 0.0
    evidence: str = ""
    verified: bool = False

class ExportRequest(BaseModel):
    course_name: str = "Course"
    items: List[ExtractItem]

@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/api/extract")
async def api_extract(
    file: Optional[UploadFile] = File(default=None),
    text: Optional[str] = Form(default=None),
):
    combined_text = ""
    if file is not None:
        suffix = os.path.splitext(file.filename)[1].lower()
        if suffix not in [".pdf", ".txt"]:
            return {"error": "Only .pdf or .txt supported."}
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(await file.read())
            tmp_path = tmp.name
        try:
            if suffix == ".pdf":
                combined_text += extract_text_from_pdf(tmp_path) + "\n"
            else:
                combined_text += open(tmp_path, "r", encoding="utf-8", errors="ignore").read() + "\n"
        finally:
            try: os.remove(tmp_path)
            except: pass

    if text:
        combined_text += text + "\n"

    combined_text = combined_text.strip()
    if not combined_text:
        return {"items": [], "llm_mode": LLMConfig.from_env().mode}

    cfg = LLMConfig.from_env()
    events = extract_events(combined_text, cfg)

    items = [ExtractItem(
        title=e.title, date=e.date, type=e.type,
        confidence=e.confidence, evidence=e.evidence, verified=e.verified
    ).model_dump() for e in events]

    return {"items": items, "llm_mode": cfg.mode}

@app.post("/api/export_ics")
def api_export(payload: ExportRequest):
    ics_items = [ICSItem(title=i.title, date=i.date, type=i.type, evidence=i.evidence) for i in payload.items]
    ics = make_ics(payload.course_name, ics_items)
    return Response(
        content=ics,
        media_type="text/calendar",
        headers={"Content-Disposition": 'attachment; filename="syllabus_calendar.ics"'}
    )
