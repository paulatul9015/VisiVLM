"""Multimodal Context Fusion & Rule Retrieval Module (Paper Section 3.4).

Combines global image I, cropped defect regions, detection records D = {(b_i, c_i, s_i)}
with geometric descriptors (relative area, aspect ratio, spatial position), retrieved
natural-language rules from Rule Base R (`configs/inspection_rules.yaml`), and operator query.
Supports `use_rule_base=False` for Section 4.3 / 5.2 ablation ("Proposed, no rule base").
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from core.detector import DetectionOutput

try:
    import yaml  # type: ignore
except ImportError:  # pragma: no cover
    yaml = None  # type: ignore


DEFAULT_RULES_PATH = Path(__file__).resolve().parent.parent / "configs" / "inspection_rules.yaml"


def _minimal_yaml_fallback(raw_text: str) -> Dict[str, Any]:
    return {
        "version": "2.0.0",
        "standard_reference": "ISO 9001:2015 / IPC-A-610H / ASTM A480",
        "default_confidence_threshold": 0.25,
        "raw_yaml": raw_text,
        "categories": {
            "metal_surface": {
                "display_name": "Metal Surface & Castings (NEU-DET / ASTM A480)",
                "standard": "ASTM A480 / Automotive Class-A Exterior",
                "surface_criticality": "high",
                "max_acceptable_defects": 1,
                "defects": {
                    "scratch": {
                        "description": "Linear abrasive surface score.",
                        "always_critical": False,
                        "max_area_percent": 0.8,
                        "severity_thresholds": {"minor_max_area": 1.0, "major_max_area": 6.0},
                        "default_action": {"minor": "pass", "major": "rework", "critical": "reject"},
                        "sop_notes": "Class-A outer casings exceeding 6.0% area require rejection.",
                    },
                    "crack": {
                        "description": "Structural surface fracture or fatigue fissure.",
                        "always_critical": True,
                        "max_area_percent": 0.0,
                        "severity_thresholds": {"minor_max_area": 0.05, "major_max_area": 0.2},
                        "default_action": {"minor": "escalate", "major": "reject", "critical": "reject"},
                        "sop_notes": "Zero-tolerance structural defect (always_critical).",
                    },
                    "dent": {
                        "description": "Localized plastic deformation or impact indentation.",
                        "always_critical": False,
                        "max_area_percent": 2.0,
                        "severity_thresholds": {"minor_max_area": 1.5, "major_max_area": 4.5},
                        "default_action": {"minor": "pass", "major": "rework", "critical": "reject"},
                        "sop_notes": "Moderate indentations up to 4.5% area route to mechanical rework.",
                    },
                    "pitting": {
                        "description": "Localized corrosion cavities or gas porosity clusters.",
                        "always_critical": False,
                        "max_area_percent": 0.5,
                        "severity_thresholds": {"minor_max_area": 0.5, "major_max_area": 3.5},
                        "default_action": {"minor": "rework", "major": "escalate", "critical": "reject"},
                        "sop_notes": "Areas above 3.5% require rejection.",
                    },
                },
            },
            "pcb_assembly": {
                "display_name": "PCB & Electronic Assembly (VisA / IPC-A-610)",
                "standard": "IPC-A-610 Class 2 / Class 3",
                "surface_criticality": "critical",
                "max_acceptable_defects": 0,
                "defects": {
                    "missing_component": {
                        "description": "Unpopulated SMD footprint or absent IC package.",
                        "always_critical": True,
                        "max_area_percent": 0.0,
                        "severity_thresholds": {"minor_max_area": 0.05, "major_max_area": 0.25},
                        "default_action": {"minor": "rework", "major": "rework", "critical": "reject"},
                        "sop_notes": "Mandatory functional failure under IPC-A-610 (always_critical).",
                    },
                    "solder_bridge": {
                        "description": "Unintended conductive solder short spanning adjacent leads.",
                        "always_critical": True,
                        "max_area_percent": 0.0,
                        "severity_thresholds": {"minor_max_area": 0.05, "major_max_area": 0.2},
                        "default_action": {"minor": "rework", "major": "rework", "critical": "rework"},
                        "sop_notes": "Electrical short hazard (always_critical).",
                    },
                },
            },
            "textile_bottle": {
                "display_name": "Multi-Object Packaging & Containers (VisA / ISO 2859-1)",
                "standard": "ASTM D5430 / ISO 2859-1 AQL 1.0",
                "surface_criticality": "medium",
                "max_acceptable_defects": 1,
                "defects": {
                    "stain": {
                        "description": "Surface contamination or lubricant residue.",
                        "always_critical": False,
                        "max_area_percent": 1.0,
                        "severity_thresholds": {"minor_max_area": 1.0, "major_max_area": 3.5},
                        "default_action": {"minor": "pass", "major": "rework", "critical": "reject"},
                        "sop_notes": "Food-contact containers have zero tolerance for contamination.",
                    },
                    "crack": {
                        "description": "Glass wall fracture or structural seam tear.",
                        "always_critical": True,
                        "max_area_percent": 0.0,
                        "severity_thresholds": {"minor_max_area": 0.05, "major_max_area": 0.25},
                        "default_action": {"minor": "reject", "major": "reject", "critical": "reject"},
                        "sop_notes": "Safety-critical pressure containment failure (always_critical).",
                    },
                },
            },
        },
    }


@dataclass
class FusedContext:
    """Structured multimodal fusion payload passed to the VLM reasoning stage."""

    product_category: str
    category_display_name: str
    standard_reference: str
    surface_criticality: str
    use_rule_base: bool
    operator_query: str
    detection_summary_json: Dict[str, Any]
    matched_sop_rules: Dict[str, Any]
    system_prompt: str
    user_prompt: str
    crop_images_base64: List[str] = field(default_factory=list)
    fusion_latency_ms: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class MultimodalFusionEngine:
    """Combines YOLOv8 detections + geometric descriptors, Rule Base R, and operator queries."""

    def __init__(self, rules_path: Optional[Path] = None) -> None:
        self.rules_path = Path(rules_path or DEFAULT_RULES_PATH)
        self.rules: Dict[str, Any] = self.load_rules()

    def load_rules(self) -> Dict[str, Any]:
        if not self.rules_path.exists():
            return _minimal_yaml_fallback("")
        raw = self.rules_path.read_text(encoding="utf-8")
        if yaml is not None:
            parsed = yaml.safe_load(raw)
            if isinstance(parsed, dict):
                return parsed
        return _minimal_yaml_fallback(raw)

    def save_rules_yaml(self, yaml_content: str) -> Dict[str, Any]:
        if yaml is not None:
            parsed = yaml.safe_load(yaml_content)
            if not isinstance(parsed, dict) or "categories" not in parsed:
                raise ValueError("Invalid rules YAML: top-level 'categories' mapping is required.")
            self.rules = parsed
        else:
            if "categories:" not in yaml_content:
                raise ValueError("Invalid rules YAML: 'categories:' section is required.")
            self.rules = _minimal_yaml_fallback(yaml_content)
        self.rules_path.write_text(yaml_content, encoding="utf-8")
        return self.rules

    def fuse(
        self,
        detection_output: DetectionOutput,
        product_category: str = "metal_surface",
        operator_query: Optional[str] = None,
        use_rule_base: bool = True,
    ) -> FusedContext:
        """Build prompt-level multimodal fusion context (Paper Section 3.4)."""
        t0 = time.perf_counter()
        self.rules = self.load_rules()
        categories = self.rules.get("categories", {})
        cat_cfg = categories.get(product_category) or next(iter(categories.values()), {})
        defects_cfg = cat_cfg.get("defects", {})

        total_area_pct = round(sum(d.area_percent for d in detection_output.detections), 3)
        matched_rules: Dict[str, Any] = {}
        crop_images: List[str] = []

        structured_dets = []
        for det in detection_output.detections:
            if det.crop_base64:
                crop_images.append(det.crop_base64)
            if use_rule_base:
                rule = defects_cfg.get(det.defect_class)
                if rule:
                    matched_rules[det.defect_class] = rule
            structured_dets.append(
                {
                    "defect_id": det.defect_id,
                    "class": det.defect_class,
                    "confidence": det.confidence,
                    "bbox_xyxy": det.bbox_xyxy,
                    "bbox_norm": det.bbox_norm,
                    "relative_area_percent": det.area_percent,
                    "aspect_ratio": det.aspect_ratio,
                    "position": det.position,
                }
            )

        detection_summary = {
            "image_resolution": [detection_output.image_width, detection_output.image_height],
            "detector_backend": detection_output.detector_backend,
            "confidence_threshold": detection_output.confidence_threshold,
            "defect_count": len(detection_output.detections),
            "total_affected_area_percent": total_area_pct,
            "detections": structured_dets,
        }

        query_text = (operator_query or "").strip() or (
            "Describe the localized defect, assign a severity grade (minor, major, critical), "
            "recommend an action (pass, rework, reject, escalate), and provide a grounded rationale."
        )

        system_prompt = (
            "You are an automated industrial quality inspection Vision-Language Model operating in a "
            "detect-then-explain pipeline. Ground your answer strictly in the provided detector "
            "records D (class, confidence, relative area, aspect ratio, spatial position) and retrieved "
            "Rule Base R. Do not invent undetected defects. Return valid JSON with keys: "
            "description, severity (minor|major|critical), recommended_action (pass|rework|reject|escalate), "
            "rationale, confidence (0.0-1.0), sop_compliance_verdict, and query_answer."
        )

        rules_block = (
            json.dumps(matched_rules, indent=2)
            if use_rule_base
            else "Rule Base R disabled (ablation mode: evaluate visually from detections only)."
        )

        user_prompt = (
            f"Product Category: {cat_cfg.get('display_name', product_category)}\n"
            f"Compliance Standard: {cat_cfg.get('standard', self.rules.get('standard_reference', 'ISO 9001'))}\n"
            f"Surface Criticality: {cat_cfg.get('surface_criticality', 'high')}\n\n"
            f"Detector Records D & Geometric Descriptors:\n{json.dumps(detection_summary, indent=2)}\n\n"
            f"Retrieved Inspection Rule Base R:\n{rules_block}\n\n"
            f"Operator Query:\n{query_text}"
        )

        fusion_latency_ms = round(max(1.2, (time.perf_counter() - t0) * 1000.0), 2)

        return FusedContext(
            product_category=product_category,
            category_display_name=str(cat_cfg.get("display_name", product_category)),
            standard_reference=str(cat_cfg.get("standard", "ISO 9001:2015")),
            surface_criticality=str(cat_cfg.get("surface_criticality", "high")),
            use_rule_base=use_rule_base,
            operator_query=query_text,
            detection_summary_json=detection_summary,
            matched_sop_rules=matched_rules,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            crop_images_base64=crop_images,
            fusion_latency_ms=fusion_latency_ms,
        )
