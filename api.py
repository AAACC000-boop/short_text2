"""
Web API for the summarization project.
"""

import argparse
from threading import Lock
from typing import List, Optional

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from infer import SummaryGenerator


class SummaryRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Input text to summarize")
    max_target_length: Optional[int] = Field(default=None, ge=8, le=256)
    num_beams: Optional[int] = Field(default=None, ge=1, le=8)
    length_penalty: Optional[float] = Field(default=None, ge=0.1, le=4.0)


class BatchSummaryRequest(BaseModel):
    texts: List[str] = Field(..., min_length=1, max_length=32, description="Multiple input texts")
    batch_size: int = Field(default=4, ge=1, le=32)
    max_target_length: Optional[int] = Field(default=None, ge=8, le=256)
    num_beams: Optional[int] = Field(default=None, ge=1, le=8)
    length_penalty: Optional[float] = Field(default=None, ge=0.1, le=4.0)


class GeneratorService:
    def __init__(self):
        self.model_path = "./outputs/best_model"
        self.device = None
        self._generator: Optional[SummaryGenerator] = None
        self._load_lock = Lock()
        self._infer_lock = Lock()

    def configure(self, model_path: str, device: Optional[str] = None) -> None:
        self.model_path = model_path
        self.device = device
        self._generator = None

    def get_generator(self) -> SummaryGenerator:
        if self._generator is None:
            with self._load_lock:
                if self._generator is None:
                    kwargs = {"model_path": self.model_path}
                    if self.device:
                        kwargs["device"] = self.device
                    self._generator = SummaryGenerator(**kwargs)
        return self._generator

    def summarize(self, request: SummaryRequest) -> dict:
        generator = self.get_generator()
        with self._infer_lock:
            summary = generator.generate(
                request.text,
                max_target_length=request.max_target_length,
                num_beams=request.num_beams,
                length_penalty=request.length_penalty
            )

        return {
            "summary": summary,
            "stats": generator.get_summary_stats(request.text, summary),
            "generation_config": generator.get_generation_config(
                max_target_length=request.max_target_length,
                num_beams=request.num_beams,
                length_penalty=request.length_penalty
            )
        }

    def summarize_batch(self, request: BatchSummaryRequest) -> dict:
        generator = self.get_generator()
        with self._infer_lock:
            summaries = generator.generate_batch(
                request.texts,
                batch_size=request.batch_size,
                max_target_length=request.max_target_length,
                num_beams=request.num_beams,
                length_penalty=request.length_penalty
            )

        items = []
        for text, summary in zip(request.texts, summaries):
            items.append({
                "text": text,
                "summary": summary,
                "stats": generator.get_summary_stats(text, summary)
            })

        return {
            "count": len(items),
            "items": items,
            "generation_config": generator.get_generation_config(
                max_target_length=request.max_target_length,
                num_beams=request.num_beams,
                length_penalty=request.length_penalty
            )
        }


service = GeneratorService()

app = FastAPI(
    title="Short Text Summarization API",
    version="1.0.0",
    description="Single-text and batch summarization service built on top of the trained T5 model."
)


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return """
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8" />
        <meta name="viewport" content="width=device-width, initial-scale=1.0" />
        <title>Summarization Playground</title>
        <style>
            :root {
                color-scheme: light;
                --bg: #f7f3ea;
                --panel: #fffdf8;
                --ink: #1e1b18;
                --accent: #c96f2d;
                --border: #e2d5c1;
            }
            body {
                margin: 0;
                font-family: Georgia, "Times New Roman", serif;
                background: radial-gradient(circle at top, #fff6dd 0%, var(--bg) 52%, #efe3cf 100%);
                color: var(--ink);
            }
            .wrap {
                max-width: 900px;
                margin: 48px auto;
                padding: 24px;
            }
            .card {
                background: rgba(255, 253, 248, 0.92);
                border: 1px solid var(--border);
                border-radius: 20px;
                padding: 24px;
                box-shadow: 0 20px 60px rgba(91, 63, 33, 0.08);
                backdrop-filter: blur(6px);
            }
            h1 {
                margin-top: 0;
                font-size: 40px;
            }
            p {
                line-height: 1.6;
            }
            textarea {
                width: 100%;
                min-height: 220px;
                border-radius: 16px;
                border: 1px solid var(--border);
                padding: 16px;
                font: inherit;
                box-sizing: border-box;
                resize: vertical;
                background: #fff;
            }
            .row {
                display: grid;
                grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
                gap: 12px;
                margin: 16px 0;
            }
            input {
                width: 100%;
                border-radius: 12px;
                border: 1px solid var(--border);
                padding: 12px;
                box-sizing: border-box;
                font: inherit;
            }
            button {
                border: 0;
                border-radius: 999px;
                background: var(--accent);
                color: white;
                padding: 12px 18px;
                font: inherit;
                cursor: pointer;
            }
            pre {
                white-space: pre-wrap;
                background: #fff;
                padding: 16px;
                border-radius: 16px;
                border: 1px solid var(--border);
                min-height: 120px;
            }
            .meta {
                color: #6e5b49;
                font-size: 14px;
            }
        </style>
    </head>
    <body>
        <div class="wrap">
            <div class="card">
                <h1>Summarization Playground</h1>
                <p>Use the trained model through the API. Swagger docs are available at <a href="/docs">/docs</a>.</p>
                <textarea id="text" placeholder="Paste a dialogue or short text here..."></textarea>
                <div class="row">
                    <input id="maxTargetLength" type="number" value="64" min="8" max="256" placeholder="max_target_length" />
                    <input id="numBeams" type="number" value="4" min="1" max="8" placeholder="num_beams" />
                    <input id="lengthPenalty" type="number" value="2.0" min="0.1" max="4" step="0.1" placeholder="length_penalty" />
                </div>
                <button id="submit">Generate Summary</button>
                <p class="meta" id="meta"></p>
                <pre id="result">Summary will appear here.</pre>
            </div>
        </div>
        <script>
            const submit = document.getElementById("submit");
            const text = document.getElementById("text");
            const result = document.getElementById("result");
            const meta = document.getElementById("meta");

            submit.addEventListener("click", async () => {
                const payload = {
                    text: text.value,
                    max_target_length: Number(document.getElementById("maxTargetLength").value),
                    num_beams: Number(document.getElementById("numBeams").value),
                    length_penalty: Number(document.getElementById("lengthPenalty").value)
                };

                result.textContent = "Generating...";
                meta.textContent = "";

                try {
                    const response = await fetch("/summarize", {
                        method: "POST",
                        headers: {"Content-Type": "application/json"},
                        body: JSON.stringify(payload)
                    });
                    const data = await response.json();
                    if (!response.ok) {
                        throw new Error(data.detail || "Request failed");
                    }
                    result.textContent = data.summary;
                    meta.textContent = `input_length=${data.stats.input_length}, summary_length=${data.stats.summary_length}, compression_ratio=${data.stats.compression_ratio}`;
                } catch (error) {
                    result.textContent = error.message;
                }
            });
        </script>
    </body>
    </html>
    """


@app.get("/health")
def health() -> dict:
    try:
        generator = service.get_generator()
        model_info = generator.get_model_info()
        return {
            "status": "ok",
            "model": model_info
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Service is unavailable: {exc}") from exc


@app.post("/summarize")
def summarize(request: SummaryRequest) -> dict:
    try:
        return service.summarize(request)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Summarization failed: {exc}") from exc


@app.post("/summarize/batch")
def summarize_batch(request: BatchSummaryRequest) -> dict:
    try:
        return service.summarize_batch(request)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Batch summarization failed: {exc}") from exc


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the summarization web API")
    parser.add_argument("--model_path", type=str, default="./outputs/best_model", help="Path to a trained model directory")
    parser.add_argument("--device", type=str, default=None, help="Inference device, for example cpu or cuda")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Host to bind")
    parser.add_argument("--port", type=int, default=8000, help="Port to bind")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    service.configure(model_path=args.model_path, device=args.device)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()