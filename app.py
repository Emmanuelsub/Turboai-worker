import base64
import io
import os
from fastapi import FastAPI, Header, HTTPException
from fpdf import FPDF
from pydantic import BaseModel
from transformers import pipeline

ML_API_KEY = os.getenv("ML_API_KEY", "")
MODEL_NAME = "wasitaigeneratedcom/ai-text-detector-small"

app = FastAPI()
detector = None


def get_detector():
    global detector
    if detector is None:
        detector = pipeline("text-classification", model=MODEL_NAME, truncation=True)
    return detector


class AnalyzeRequest(BaseModel):
    text: str
    title: str = "WhatsApp Document"


def chunk_words(text: str, max_words: int = 10000, chunk_size: int = 250):
    words = text.split()[:max_words]
    for i in range(0, len(words), chunk_size):
        yield " ".join(words[i : i + chunk_size])


def build_pdf_base64(title: str, word_count: int, avg_ai_score: float, chunks: list[dict]) -> str:
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=12)
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 15)
    pdf.cell(0, 10, "TurboAI Detection Report", ln=True)
    pdf.set_font("Helvetica", "", 11)
    pdf.cell(0, 8, f"Source: {title[:80]}", ln=True)
    pdf.cell(0, 8, f"Words analyzed: {word_count} | Average AI probability: {avg_ai_score:.1%}", ln=True)
    pdf.ln(4)
    pdf.set_font("Helvetica", "", 9)
    for idx, item in enumerate(chunks, start=1):
        pdf.multi_cell(0, 5, f"Chunk {idx}: AI {item['ai_score']:.1%} ({item['label']}) - {item['preview']}")
        pdf.ln(1)
    out = io.BytesIO()
    pdf.output(out)
    return base64.b64encode(out.getvalue()).decode("ascii")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/analyze")
def analyze(req: AnalyzeRequest, x_api_key: str | None = Header(default=None)):
    if ML_API_KEY and x_api_key != ML_API_KEY:
        raise HTTPException(status_code=401, detail="Invalid API key")

    clf = get_detector()
    results = []
    for chunk in chunk_words(req.text):
        pred = clf(chunk)[0]
        label = str(pred.get("label", "")).upper()
        score = float(pred.get("score", 0.0))
        ai_score = score if ("AI" in label or "FAKE" in label or "GENERATED" in label or label == "LABEL_1") else 1.0 - score
        results.append({"label": label, "ai_score": ai_score, "preview": chunk[:120].replace("\n", " ")})

    if not results:
        raise HTTPException(status_code=400, detail="No text provided")

    avg_ai = sum(r["ai_score"] for r in results) / len(results)
    pdf_b64 = build_pdf_base64(req.title, len(req.text.split()[:10000]), avg_ai, results)
    return {"avg_ai_score": avg_ai, "chunks": len(results), "pdf_base64": pdf_b64}
