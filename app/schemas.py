"""Pydantic schemas for the FastAPI Industrial Defect Inspection API (Paper Sections 3–5)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class DefectBoxSchema(BaseModel):
    defect_id: str
    defect_class: str
    confidence: float
    bbox_xyxy: List[int]
    bbox_norm: List[float]
    area_percent: float
    aspect_ratio: float
    position: str
    crop_base64: Optional[str] = None


class DetectionSchema(BaseModel):
    image_width: int
    image_height: int
    detections: List[DefectBoxSchema]
    confidence_threshold: float
    preprocessing_ms: float
    latency_ms: float
    detector_backend: str
    annotated_image_base64: Optional[str] = None


class MesJsonSchema(BaseModel):
    """Strict 4-field MES JSON payload defined in Paper Section 3.5."""

    description: str
    severity: str
    recommended_action: str
    rationale: str


class VLMReportSchema(MesJsonSchema):
    confidence: float
    sop_compliance_verdict: str
    query_answer: str
    vlm_backend: str
    latency_ms: float
    early_exit_no_defect: bool = False
    post_check_applied: bool = False
    post_check_note: Optional[str] = None


class InspectionResponse(BaseModel):
    filename: str
    product_category: str
    detection: DetectionSchema
    fusion_context: Dict[str, Any]
    report: VLMReportSchema
    mes_json: MesJsonSchema
    total_latency_ms: float


class BatchInspectionResponse(BaseModel):
    total_images: int
    results: List[InspectionResponse]
    summary_rows: List[Dict[str, Any]]


class RulesUpdateRequest(BaseModel):
    yaml_content: str = Field(..., min_length=10, description="Full YAML content for configs/inspection_rules.yaml")


class ExportRequest(BaseModel):
    title: str = "Industrial Defect Inspection Report"
    records: List[Dict[str, Any]]
