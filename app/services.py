"""Application service layer coordinating the 5-stage detect-then-explain pipeline (Paper Section 3)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from core.detector import YOLODefectDetector
from core.evaluator import BenchmarkEvaluator
from core.fusion import DEFAULT_RULES_PATH, MultimodalFusionEngine
from core.report_generator import ReportGenerator
from core.vlm_engine import VLMEngine


class InspectionService:
    """Facade managing the complete five-stage multi-modal inspection lifecycle."""

    def __init__(
        self,
        rules_path: Optional[Path] = None,
        samples_dir: Optional[Path] = None,
        vlm_mode: Optional[str] = None,
    ) -> None:
        self.root_dir = Path(__file__).resolve().parent.parent
        self.samples_dir = Path(samples_dir or self.root_dir / "data" / "samples")
        self.rules_path = Path(rules_path or DEFAULT_RULES_PATH)
        self.detector = YOLODefectDetector(samples_gt_path=str(self.samples_dir / "ground_truth.json"))
        self.fusion = MultimodalFusionEngine(rules_path=self.rules_path)
        self.vlm = VLMEngine(mode=vlm_mode)
        self.evaluator = BenchmarkEvaluator(
            detector=self.detector,
            fusion=self.fusion,
            vlm=self.vlm,
            samples_dir=self.samples_dir,
        )
        self.reporter = ReportGenerator()

    def inspect_single(
        self,
        image_bytes: bytes,
        filename: str,
        product_category: str = "metal_surface",
        operator_query: Optional[str] = None,
        vlm_mode: Optional[str] = None,
        conf_threshold: Optional[float] = None,
        use_rule_base: bool = True,
    ) -> Dict[str, Any]:
        """Run Stages 1–5 (Preprocess -> YOLO -> Fusion & Retrieval -> VLM -> Post-Check)."""
        detection = self.detector.detect(
            image_bytes=image_bytes,
            filename=filename,
            product_category=product_category,
            conf_threshold=conf_threshold,
        )
        fused = self.fusion.fuse(
            detection_output=detection,
            product_category=product_category,
            operator_query=operator_query,
            use_rule_base=use_rule_base,
        )
        engine = VLMEngine(mode=vlm_mode) if vlm_mode else self.vlm
        report = engine.analyze(
            fused_context=fused,
            detection_output=detection,
            image_bytes=image_bytes,
        )
        total_latency_ms = round(
            detection.preprocessing_ms + detection.latency_ms + fused.fusion_latency_ms + report.latency_ms,
            2,
        )
        return {
            "filename": filename,
            "product_category": product_category,
            "detection": detection.to_dict(),
            "fusion_context": fused.to_dict(),
            "report": report.to_dict(),
            "mes_json": report.to_mes_json(),
            "total_latency_ms": total_latency_ms,
        }

    def summarize_for_export(self, inspection_result: Dict[str, Any]) -> Dict[str, Any]:
        """Flatten a full inspection response into a tabular row for CSV/PDF export."""
        det = inspection_result["detection"]
        fused = inspection_result["fusion_context"]
        rep = inspection_result["report"]
        detections = det.get("detections", [])
        primary = detections[0]["defect_class"] if detections else "none"
        total_area = round(sum(d.get("area_percent", 0.0) for d in detections), 3)
        return {
            "filename": inspection_result["filename"],
            "product_category": inspection_result["product_category"],
            "defect_count": len(detections),
            "primary_defect": primary,
            "total_area_percent": total_area,
            "severity": rep["severity"],
            "recommended_action": rep["recommended_action"],
            "confidence": rep["confidence"],
            "preprocessing_ms": det.get("preprocessing_ms", 0.0),
            "yolo_ms": det["latency_ms"],
            "fusion_ms": fused.get("fusion_latency_ms", 0.0),
            "vlm_ms": rep["latency_ms"],
            "total_ms": inspection_result["total_latency_ms"],
            "post_check_applied": rep.get("post_check_applied", False),
            "sop_compliance_verdict": rep["sop_compliance_verdict"],
            "description": rep["description"],
        }

    def list_samples(self) -> List[Dict[str, Any]]:
        """List all sample images and ground truth metadata from `data/samples/`."""
        gt_file = self.samples_dir / "ground_truth.json"
        if not gt_file.exists():
            return []
        payload = json.loads(gt_file.read_text(encoding="utf-8"))
        return payload.get("samples", [])

    def get_rules_yaml(self) -> str:
        return self.rules_path.read_text(encoding="utf-8")

    def update_rules_yaml(self, yaml_content: str) -> Dict[str, Any]:
        return self.fusion.save_rules_yaml(yaml_content)
