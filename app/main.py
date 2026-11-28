"""FastAPI Backend Server for Multi-Modal Industrial Defect Inspection.

Paper: "Multi-Modal Vision-Language Architecture for Automated Industrial Defect Inspection"
Authors: Atul Pal, Sparsh Mavi, Tushar Malhotra (Guide) — Galgotias University, Greater Noida, India.

Launch locally via:
    uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import List, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles

from app.schemas import (
    BatchInspectionResponse,
    ExportRequest,
    InspectionResponse,
    RulesUpdateRequest,
)
from app.services import InspectionService

load_dotenv()

ROOT_DIR = Path(__file__).resolve().parent.parent
DIST_DIR = ROOT_DIR / "dist"

app = FastAPI(
    title="Multi-Modal Vision-Language Industrial Defect Inspection API",
    version="2.0.0",
    description=(
        "Five-stage Detect-then-Explain industrial QA pipeline: Preprocessing, Single-Stage YOLO Detection, "
        "Geometric Descriptor & Rule Base R Fusion, MES JSON VLM Reasoning, and Deterministic Severity Post-Check."
    ),
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

if (DIST_DIR / "assets").is_dir():
    app.mount("/assets", StaticFiles(directory=str(DIST_DIR / "assets")), name="assets")

service = InspectionService()


@app.api_route("/", methods=["GET", "HEAD"], include_in_schema=False)
def root() -> Response:
    index_html = DIST_DIR / "index.html"
    if index_html.is_file():
        return FileResponse(index_html, media_type="text/html")
    html = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>VisiLang QA — Industrial Defect Inspection API</title>
  <style>
    body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #f8fafc; color: #0f172a; margin: 0; padding: 48px 20px; }
    .card { max-width: 640px; margin: 0 auto; background: #fff; border: 1px solid #e2e8f0; border-radius: 8px; padding: 32px; }
    h1 { margin: 0 0 8px; font-size: 20px; }
    p { margin: 0 0 20px; color: #475569; font-size: 14px; line-height: 1.5; }
    .links { display: flex; flex-wrap: wrap; gap: 10px; }
    a { display: inline-block; padding: 9px 14px; border-radius: 6px; text-decoration: none; font-size: 13px; font-weight: 500; border: 1px solid #cbd5e1; color: #0f172a; }
    a.primary { background: #1d4ed8; border-color: #1d4ed8; color: #fff; }
    code { background: #f1f5f9; padding: 2px 6px; border-radius: 4px; font-size: 12px; }
  </style>
</head>
<body>
  <div class="card">
    <h1>VisiLang QA — FastAPI Inspection Service</h1>
    <p>The Python FastAPI backend is live. Use Swagger UI below to run live inspections, or deploy with the Node runtime (<code>npm install --include=dev &amp;&amp; npm run build</code> / <code>npm start</code>) to serve the full React dashboard.</p>
    <div class="links">
      <a class="primary" href="/docs">Open Swagger API Docs (/docs)</a>
      <a href="/health">Health Check (/health)</a>
      <a href="/samples">Sample Specimens (/samples)</a>
      <a href="/rules">Inspection Rules (/rules)</a>
      <a href="/ieee/filled-pdf">Filled IEEE Paper PDF</a>
    </div>
  </div>
</body>
</html>"""
    return HTMLResponse(content=html)


@app.get("/ieee/filled-pdf")
def download_filled_ieee_pdf() -> FileResponse:
    pdf_path = ROOT_DIR / "public" / "assets" / "aistudio" / "IEEE_Paper_Filled_Defect_Inspection.pdf"
    if not pdf_path.is_file():
        raise HTTPException(status_code=404, detail="Filled IEEE Paper PDF not found.")
    return FileResponse(
        pdf_path,
        media_type="application/pdf",
        filename="IEEE_Paper_Filled_Defect_Inspection.pdf",
    )


@app.get("/health")
def health_check() -> dict:
    return {
        "status": "ok",
        "vlm_mode": service.vlm.mode,
        "detector_demo_mode": service.detector.demo_mode,
        "samples_available": len(service.list_samples()),
    }


@app.get("/samples")
def list_samples() -> dict:
    return {"samples": service.list_samples()}


@app.get("/samples/{filename}")
def get_sample_image(filename: str) -> FileResponse:
    safe_name = os.path.basename(filename)
    path = service.samples_dir / safe_name
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"Sample image '{safe_name}' not found.")
    return FileResponse(path, media_type="image/png")


@app.post("/inspect", response_model=InspectionResponse)
async def inspect_image(
    file: UploadFile = File(...),
    product_category: str = Form("metal_surface"),
    operator_query: Optional[str] = Form(None),
    vlm_mode: Optional[str] = Form(None),
    conf_threshold: float = Form(0.25),
    use_rule_base: bool = Form(True),
) -> dict:
    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    return service.inspect_single(
        image_bytes=image_bytes,
        filename=file.filename or "uploaded_part.png",
        product_category=product_category,
        operator_query=operator_query,
        vlm_mode=vlm_mode,
        conf_threshold=conf_threshold,
        use_rule_base=use_rule_base,
    )


@app.post("/inspect/batch", response_model=BatchInspectionResponse)
async def inspect_batch(
    files: List[UploadFile] = File(...),
    product_category: str = Form("metal_surface"),
    operator_query: Optional[str] = Form(None),
    vlm_mode: Optional[str] = Form(None),
    conf_threshold: float = Form(0.25),
    use_rule_base: bool = Form(True),
) -> dict:
    if not files:
        raise HTTPException(status_code=400, detail="No files provided for batch inspection.")
    results = []
    summary_rows = []
    for f in files:
        raw = await f.read()
        if not raw:
            continue
        res = service.inspect_single(
            image_bytes=raw,
            filename=f.filename or "batch_part.png",
            product_category=product_category,
            operator_query=operator_query,
            vlm_mode=vlm_mode,
            conf_threshold=conf_threshold,
            use_rule_base=use_rule_base,
        )
        results.append(res)
        summary_rows.append(service.summarize_for_export(res))
    return {
        "total_images": len(results),
        "results": results,
        "summary_rows": summary_rows,
    }


@app.post("/evaluate")
def run_evaluation(iou_threshold: float = 0.50, conf_threshold: float = 0.25) -> dict:
    try:
        summary = service.evaluator.run_benchmark(
            iou_threshold=iou_threshold,
            conf_threshold=conf_threshold,
        )
        return summary.to_dict()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/rules")
def get_rules() -> dict:
    return {
        "yaml_content": service.get_rules_yaml(),
        "parsed": service.fusion.load_rules(),
    }


@app.put("/rules")
def update_rules(payload: RulesUpdateRequest) -> dict:
    try:
        parsed = service.update_rules_yaml(payload.yaml_content)
        return {"status": "saved", "parsed": parsed}
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/report/csv")
def export_csv(payload: ExportRequest) -> Response:
    csv_text = service.reporter.generate_csv(payload.records)
    return Response(
        content=csv_text,
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=inspection_report.csv"},
    )


@app.post("/report/pdf")
def export_pdf(payload: ExportRequest) -> Response:
    pdf_bytes = service.reporter.generate_pdf(payload.records, title=payload.title)
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": "attachment; filename=inspection_report.pdf"},
    )
