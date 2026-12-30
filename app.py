import base64
import io
import json
import os
import urllib.error
import urllib.request
from typing import Optional

from fastapi import FastAPI, Header, HTTPException
from fpdf import FPDF
from pydantic import BaseModel

ML_API_KEY = os.getenv("ML_API_KEY", "")
HF_TOKEN = os.getenv("HF_TOKEN", "")
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
MODEL_NAME = os.getenv("MODEL_NAME", "openai-community/roberta-large-openai-detector")
OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "openrouter/free")

app = FastAPI(title="TurboAI Worker")


class AnalyzeRequest(BaseModel):
    text: Optional[str] = None
    content: Optional[str] = None
    input: Optional[str] = None


def verify_api_key(x_api_key: Optional[str], authorization: Optional[str]) -> None:
    if not ML_API_KEY:
        return
    token = x_api_key
    if not token and authorization and authorization.lower().startswith("bearer "):
        token = authorization.split(" ", 1)[1].strip()
    if token != ML_API_KEY:
        raise HTTPException(status_code=401, detail="Unauthorized")


def _http_post_json(url: str, payload: dict, headers: dict, timeout: int = 25) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req_headers = {"Content-Type": "application/json", **headers}
    req = urllib.request.Request(url, data=data, headers=req_headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = resp.read().decode("utf-8", errors="replace")
        return json.loads(body) if body else {}


def detect_ai_score(text: str) -> tuple[float, str, str]:
    # 1. Try Hugging Face Inference API if HF_TOKEN is set
    if HF_TOKEN:
        hf_url = f"https://router.huggingface.co/hf-inference/models/{MODEL_NAME}"
        try:
            res = _http_post_json(
                hf_url,
                {"inputs": text[:4000]},
                {"Authorization": f"Bearer {HF_TOKEN}"},
            )
            candidates = res[0] if isinstance(res, list) and res and isinstance(res[0], list) else res
            if isinstance(candidates, list):
                ai_prob = 0.0
                for item in candidates:
                    label = str(item.get("label", "")).lower()
                    score = float(item.get("score", 0.0))
                    if any(k in label for k in ("ai", "fake", "generated", "chatgpt")):
                        ai_prob = max(ai_prob, score)
                    elif any(k in label for k in ("human", "real")):
                        ai_prob = max(ai_prob, 1.0 - score)
                return round(ai_prob * 100, 2), f"hf:{MODEL_NAME}", "Likely AI-generated" if ai_prob >= 0.5 else "Likely human-written"
        except (urllib.error.URLError, TimeoutError, ValueError, KeyError, TypeError):
            pass

    # 2. Fallback to OpenRouter if configured
    if OPENROUTER_API_KEY:
        prompt = (
            "Estimate the probability (0 to 100) that the following text was written by AI. "
            'Reply ONLY with JSON like {"ai_probability": 42, "verdict": "Mixed/Uncertain"}.\n\n'
            f"TEXT:\n{text[:4000]}"
        )
        try:
            res = _http_post_json(
                "https://openrouter.ai/api/v1/chat/completions",
                {
                    "model": OPENROUTER_MODEL,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0,
                },
                {
                    "Authorization": f"Bearer {OPENROUTER_API_KEY}",
                    "HTTP-Referer": "https://turboaiultra.netlify.app",
                    "X-Title": "TurboAI",
                },
            )
            content = res["choices"][0]["message"]["content"].strip()
            start = content.find("{")
            end = content.rfind("}") + 1
            if start != -1 and end > start:
                parsed = json.loads(content[start:end])
                prob = max(0.0, min(100.0, float(parsed.get("ai_probability", 50.0))))
                verdict = str(parsed.get("verdict") or ("Likely AI-generated" if prob >= 50 else "Likely human-written"))
                return round(prob, 2), f"openrouter:{OPENROUTER_MODEL}", verdict
        except (urllib.error.URLError, TimeoutError, ValueError, KeyError, TypeError):
            pass

    raise HTTPException(
        status_code=503,
        detail="No external inference provider succeeded. Set HF_TOKEN or OPENROUTER_API_KEY in Render.",
    )


def build_pdf_base64(text: str, ai_probability: float, verdict: str, provider: str) -> str:
    pdf = FPDF()
    pdf.add_page()
    pdf.set_auto_page_break(auto=True, margin=15)

    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, "TurboAI Detection Report", ln=True)

    pdf.set_font("Helvetica", "", 11)
    pdf.cell(0, 8, f"Verdict: {verdict}", ln=True)
    pdf.cell(0, 8, f"AI Probability: {ai_probability}%", ln=True)
    pdf.cell(0, 8, f"Engine: {provider}", ln=True)
    pdf.ln(4)

    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "Analyzed Excerpt", ln=True)
    pdf.set_font("Helvetica", "", 10)
    safe_excerpt = text[:1500].encode("latin-1", "replace").decode("latin-1")
    pdf.multi_cell(0, 6, safe_excerpt)

    raw_bytes = pdf.output(dest="S")
    if isinstance(raw_bytes, str):
        pdf_bytes = raw_bytes.encode("latin-1")
    else:
        pdf_bytes = bytes(raw_bytes)

    buf = io.BytesIO(pdf_bytes)
    return base64.b64encode(buf.getvalue()).decode("ascii")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/analyze")
def analyze(
    payload: AnalyzeRequest,
    x_api_key: Optional[str] = Header(default=None),
    authorization: Optional[str] = Header(default=None),
):
    verify_api_key(x_api_key, authorization)

    text = (payload.text or payload.content or payload.input or "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="Missing text to analyze")

    ai_probability, provider, verdict = detect_ai_score(text)
    pdf_base64 = build_pdf_base64(text, ai_probability, verdict, provider)

    return {
        "ai_probability": ai_probability,
        "human_probability": round(100.0 - ai_probability, 2),
        "verdict": verdict,
        "provider": provider,
        "pdf_base64": pdf_base64,
    }
