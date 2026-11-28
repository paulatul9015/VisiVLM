"""Dual-Mode Vision-Language Model (VLM) Reasoning Engine (Paper Section 3.5 & 3.6).

Implements:
  - Step 3 Early-Exit (Section 3.7): When D is empty, returns a no-defect report immediately (0 ms VLM).
  - Strict 4-field MES JSON schema (Section 3.5):
        { description, severity (minor|major|critical), recommended_action (pass|rework|reject|escalate), rationale }
  - Deterministic Severity Post-Check (Section 3.6): If any detected class is marked `always_critical: true`
    in Rule Base R, enforces severity >= 'critical' regardless of VLM output.
  - Backends: `demo`, `gemini` (google-genai), `openai`, and `local` (Qwen2.5-VL / LLaVA 4-bit LoRA).
"""

from __future__ import annotations

import base64
import json
import os
import time
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional

from core.detector import DetectionOutput
from core.fusion import FusedContext


@dataclass
class VLMInspectionReport:
    """Structured Vision-Language inspection report aligned with Paper Section 3.5–3.6."""

    description: str
    severity: str  # none | minor | major | critical
    recommended_action: str  # pass | rework | reject | escalate
    rationale: str
    confidence: float
    sop_compliance_verdict: str
    query_answer: str
    vlm_backend: str
    latency_ms: float
    early_exit_no_defect: bool = False
    post_check_applied: bool = False
    post_check_note: Optional[str] = None

    def to_mes_json(self) -> Dict[str, str]:
        """Return the strict 4-field MES JSON payload defined in Paper Section 3.5."""
        return {
            "description": self.description,
            "severity": self.severity,
            "recommended_action": self.recommended_action,
            "rationale": self.rationale,
        }

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


_ROOT_CAUSE_KNOWLEDGE: Dict[str, Dict[str, str]] = {
    "scratch": {
        "cause": "Likely caused by abrasive particulate on conveyor guide rails or worn CNC fixture clamps.",
        "mitigation": "Inspect transfer rollers and verify soft-jaw fixture pads.",
    },
    "crack": {
        "cause": "Indicates residual thermal stress during cooling, casting cold shut, or cyclic overload.",
        "mitigation": "Quarantine lot and audit quench profile and forming press tonnage.",
    },
    "dent": {
        "cause": "Result of localized mechanical impact during stamping ejection or misaligned robotic gripper.",
        "mitigation": "Recalibrate end-effector grip force and inspect transfer chute liners.",
    },
    "missing_component": {
        "cause": "Caused by SMT pick-and-place nozzle vacuum loss, feeder jam, or insufficient solder paste.",
        "mitigation": "Verify SMT feeder index sensor, inspect SPI solder volume, and route to rework.",
    },
    "solder_bridge": {
        "cause": "Excessive solder paste deposition or stencil aperture smear bridging fine-pitch IC leads.",
        "mitigation": "Clean stencil underside, rework bridge via braid, and verify with AOI.",
    },
    "stain": {
        "cause": "Lubricant mist drip from overhead spindle or incomplete ultrasonic wash cycle.",
        "mitigation": "Audit wash tank filtration conductivity and pneumatic seals.",
    },
    "pitting": {
        "cause": "Micro-galvanic corrosion from chloride coolant residue or entrapped casting gas porosity.",
        "mitigation": "Inspect coolant pH concentration and review vacuum-assist casting logs.",
    },
    "inclusion": {
        "cause": "Non-metallic oxide or slag embedded during hot steel strip rolling.",
        "mitigation": "Inspect rolling mill descaling nozzles and tundish filtration.",
    },
    "crazing": {
        "cause": "Thermal fatigue micro-crack network formed during uneven strip annealing.",
        "mitigation": "Reject steel coil and calibrate annealing furnace zone profile.",
    },
}


def apply_deterministic_post_check(
    report: VLMInspectionReport,
    detection_output: DetectionOutput,
    fused_context: FusedContext,
) -> VLMInspectionReport:
    """Enforce Paper Section 3.6 deterministic severity post-check against Rule Base R."""
    if not fused_context.use_rule_base or not detection_output.detections:
        return report

    for det in detection_output.detections:
        rule = fused_context.matched_sop_rules.get(det.defect_class, {})
        if rule.get("always_critical"):
            if report.severity != "critical":
                prev = report.severity
                report.severity = "critical"
                actions = rule.get("default_action", {})
                report.recommended_action = str(actions.get("critical", "reject"))
                report.post_check_applied = True
                report.post_check_note = (
                    f"Deterministic post-check raised severity from '{prev}' to 'critical' "
                    f"because '{det.defect_class}' is marked always_critical in Rule Base R."
                )
            else:
                report.post_check_applied = True
                report.post_check_note = (
                    f"Deterministic post-check confirmed 'critical' floor for always_critical "
                    f"class '{det.defect_class}'."
                )
            break
    return report


class VLMEngine:
    """Unified Vision-Language reasoning interface with Demo, Gemini, OpenAI, and Local HF modes."""

    def __init__(self, mode: Optional[str] = None) -> None:
        env_demo = os.getenv("DEMO_MODE", "true").lower() in ("1", "true", "yes")
        env_mode = os.getenv("VLM_MODE", "demo" if env_demo else "gemini").lower()
        self.mode = (mode or env_mode).lower()
        self._local_model: Any = None
        self._local_processor: Any = None

    def analyze(
        self,
        fused_context: FusedContext,
        detection_output: DetectionOutput,
        image_bytes: Optional[bytes] = None,
    ) -> VLMInspectionReport:
        """Run Stage 4 (VLM Reasoning) & Stage 5 (Deterministic Severity Post-Check)."""
        # Paper Section 3.7 Step 3: If D is empty, return a no-defect report and stop.
        if not detection_output.detections:
            return VLMInspectionReport(
                description=(
                    f"No defect detected across the inspected {fused_context.category_display_name} "
                    f"frame ({detection_output.image_width}x{detection_output.image_height} px) "
                    f"at confidence threshold T={detection_output.confidence_threshold:.2f}."
                ),
                severity="none",
                recommended_action="pass",
                rationale=(
                    "Detector output D is empty above threshold T; early-exit no-defect rule "
                    "(Algorithm Step 3) cleared the unit without invoking VLM generation."
                ),
                confidence=0.97,
                sop_compliance_verdict=f"COMPLIANT with {fused_context.standard_reference}",
                query_answer=(
                    f"Regarding '{fused_context.operator_query}': Zero defects localized above "
                    f"threshold T={detection_output.confidence_threshold:.2f}; unit passes inspection."
                ),
                vlm_backend="early-exit (no-defect bypass)",
                latency_ms=0.0,
                early_exit_no_defect=True,
                post_check_applied=False,
                post_check_note=None,
            )

        if self.mode == "gemini" and os.getenv("GEMINI_API_KEY"):
            report = self._analyze_gemini(fused_context, image_bytes)
        elif self.mode == "openai" and os.getenv("OPENAI_API_KEY"):
            report = self._analyze_openai(fused_context, image_bytes)
        elif self.mode == "local":
            try:
                report = self._analyze_local_hf(fused_context, image_bytes)
            except Exception as exc:
                report = self._analyze_demo(fused_context, detection_output)
                report.vlm_backend = f"demo-fallback (local hf unavailable: {exc.__class__.__name__})"
        else:
            report = self._analyze_demo(fused_context, detection_output)

        return apply_deterministic_post_check(report, detection_output, fused_context)

    def _analyze_demo(
        self, fused_context: FusedContext, detection_output: DetectionOutput
    ) -> VLMInspectionReport:
        t0 = time.perf_counter()
        detections = detection_output.detections
        sev_rank = {"minor": 1, "major": 2, "critical": 3}
        top_sev = "minor"
        chosen_action = "pass"
        descriptions: List[str] = []
        rationales: List[str] = []
        confidences: List[float] = []

        for det in detections:
            rule = fused_context.matched_sop_rules.get(det.defect_class, {}) if fused_context.use_rule_base else {}
            thresholds = rule.get("severity_thresholds", {"minor_max_area": 2.0, "major_max_area": 7.0})
            actions = rule.get("default_action", {"minor": "pass", "major": "rework", "critical": "reject"})
            area = det.area_percent

            if area <= thresholds.get("minor_max_area", 2.0):
                sev = "minor"
            elif area <= thresholds.get("major_max_area", 7.0):
                sev = "major"
            else:
                sev = "critical"
            act = str(actions.get(sev, "reject"))

            # Operator strict context escalation when Rule Base R is enabled
            q_low = fused_context.operator_query.lower()
            if fused_context.use_rule_base and any(
                kw in q_low for kw in ("outer casing", "automotive", "class-a", "safety", "food-contact", "pressure")
            ):
                if sev == "minor":
                    sev, act = "major", "rework"
                elif sev == "major" and area > float(rule.get("max_area_percent", 1.0)):
                    sev, act = "critical", "reject"

            if sev_rank[sev] >= sev_rank[top_sev]:
                top_sev = sev
                chosen_action = act

            descriptions.append(
                f"{det.defect_class.replace('_', ' ')} in the {det.position} region "
                f"(area={det.area_percent:.2f}%, aspect={det.aspect_ratio:.2f}, conf={det.confidence:.2f})"
            )
            kb = _ROOT_CAUSE_KNOWLEDGE.get(
                det.defect_class,
                {"cause": "Process variation during fabrication.", "mitigation": "Review station calibration."},
            )
            sop_excerpt = f" Rule Base R: {rule.get('sop_notes')}" if rule.get("sop_notes") else ""
            rationales.append(f"{det.defect_class.replace('_', ' ').title()}: {kb['cause']} {kb['mitigation']}{sop_excerpt}")
            confidences.append(det.confidence)

        avg_conf = round(sum(confidences) / max(1, len(confidences)), 4)
        total_area = fused_context.detection_summary_json.get("total_affected_area_percent", 0.0)
        non_compliant = chosen_action in ("rework", "reject", "escalate")
        verdict = (
            f"NON-COMPLIANT with {fused_context.standard_reference} ({len(detections)} defect(s), {total_area:.2f}% area)"
            if non_compliant
            else f"COMPLIANT under {fused_context.standard_reference} (within minor tolerance)"
        )
        primary = detections[0]
        query_answer = (
            f"Regarding '{fused_context.operator_query}': The localized {primary.defect_class.replace('_', ' ')} "
            f"in the {primary.position} region ({primary.area_percent:.2f}% relative area) is graded '{top_sev}' "
            f"with recommended action '{chosen_action}'."
        )
        latency_ms = round(max(42.0 + len(detections) * 8.2, (time.perf_counter() - t0) * 1000.0), 2)

        return VLMInspectionReport(
            description=f"Localized {len(detections)} defect(s) on {fused_context.category_display_name}: " + "; ".join(descriptions) + ".",
            severity=top_sev,
            recommended_action=chosen_action,
            rationale=" ".join(rationales),
            confidence=avg_conf,
            sop_compliance_verdict=verdict,
            query_answer=query_answer,
            vlm_backend="deterministic-vlm-simulator (DEMO_MODE)",
            latency_ms=latency_ms,
        )

    def _analyze_gemini(
        self, fused_context: FusedContext, image_bytes: Optional[bytes]
    ) -> VLMInspectionReport:
        from google import genai  # type: ignore
        from google.genai import types  # type: ignore

        t0 = time.perf_counter()
        client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
        model_name = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

        parts: List[Any] = []
        if image_bytes:
            parts.append(types.Part.from_bytes(data=image_bytes, mime_type="image/png"))
        for crop_b64 in fused_context.crop_images_base64[:2]:
            parts.append(types.Part.from_bytes(data=base64.b64decode(crop_b64), mime_type="image/png"))
        parts.append(fused_context.user_prompt)

        response = client.models.generate_content(
            model=model_name,
            contents=parts,
            config=types.GenerateContentConfig(
                system_instruction=fused_context.system_prompt,
                response_mime_type="application/json",
            ),
        )
        parsed = json.loads((response.text or "{}").strip())
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        sev = str(parsed.get("severity", "major")).lower()
        act = str(parsed.get("recommended_action", "rework")).lower()
        return VLMInspectionReport(
            description=str(parsed.get("description", "")),
            severity=sev if sev in ("minor", "major", "critical") else "major",
            recommended_action=act if act in ("pass", "rework", "reject", "escalate") else "rework",
            rationale=str(parsed.get("rationale", "")),
            confidence=float(parsed.get("confidence", 0.90)),
            sop_compliance_verdict=str(parsed.get("sop_compliance_verdict", "Reviewed under Rule Base R")),
            query_answer=str(parsed.get("query_answer", "")),
            vlm_backend=f"gemini-api ({model_name})",
            latency_ms=latency_ms,
        )

    def _analyze_openai(
        self, fused_context: FusedContext, image_bytes: Optional[bytes]
    ) -> VLMInspectionReport:
        from openai import OpenAI  # type: ignore

        t0 = time.perf_counter()
        client = OpenAI(
            api_key=os.environ["OPENAI_API_KEY"],
            base_url=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
        )
        model_name = os.getenv("OPENAI_VLM_MODEL", "gpt-4o-mini")
        content: List[Dict[str, Any]] = [{"type": "text", "text": fused_context.user_prompt}]
        if image_bytes:
            b64 = base64.b64encode(image_bytes).decode("ascii")
            content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}})

        resp = client.chat.completions.create(
            model=model_name,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": fused_context.system_prompt},
                {"role": "user", "content": content},
            ],
        )
        parsed = json.loads(resp.choices[0].message.content or "{}")
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        sev = str(parsed.get("severity", "major")).lower()
        act = str(parsed.get("recommended_action", "rework")).lower()
        return VLMInspectionReport(
            description=str(parsed.get("description", "")),
            severity=sev if sev in ("minor", "major", "critical") else "major",
            recommended_action=act if act in ("pass", "rework", "reject", "escalate") else "rework",
            rationale=str(parsed.get("rationale", "")),
            confidence=float(parsed.get("confidence", 0.88)),
            sop_compliance_verdict=str(parsed.get("sop_compliance_verdict", "")),
            query_answer=str(parsed.get("query_answer", "")),
            vlm_backend=f"openai-compatible ({model_name})",
            latency_ms=latency_ms,
        )

    def _analyze_local_hf(
        self, fused_context: FusedContext, image_bytes: Optional[bytes]
    ) -> VLMInspectionReport:
        import io
        import torch  # type: ignore
        from PIL import Image  # type: ignore
        from transformers import AutoProcessor, BitsAndBytesConfig  # type: ignore

        model_id = os.getenv("LOCAL_VLM_MODEL", "Qwen/Qwen2.5-VL-3B-Instruct")
        load_4bit = os.getenv("LOCAL_VLM_LOAD_4BIT", "true").lower() in ("1", "true", "yes")
        if self._local_model is None:
            quant_cfg = (
                BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_quant_type="nf4",
                )
                if (load_4bit and torch.cuda.is_available())
                else None
            )
            if "qwen" in model_id.lower():
                from transformers import Qwen2_5_VLForConditionalGeneration  # type: ignore

                self._local_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                    model_id, quantization_config=quant_cfg, device_map="auto"
                )
            else:
                from transformers import LlavaForConditionalGeneration  # type: ignore

                self._local_model = LlavaForConditionalGeneration.from_pretrained(
                    model_id, quantization_config=quant_cfg, device_map="auto"
                )
            self._local_processor = AutoProcessor.from_pretrained(model_id)

        t0 = time.perf_counter()
        pil_img = Image.open(io.BytesIO(image_bytes)).convert("RGB") if image_bytes else None
        prompt = f"{fused_context.system_prompt}\n\n{fused_context.user_prompt}"
        inputs = self._local_processor(text=[prompt], images=[pil_img] if pil_img else None, return_tensors="pt")
        inputs = {k: v.to(self._local_model.device) for k, v in inputs.items()}
        generated_ids = self._local_model.generate(**inputs, max_new_tokens=384)
        decoded = self._local_processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        start, end = decoded.find("{"), decoded.rfind("}") + 1
        parsed = json.loads(decoded[start:end]) if start != -1 and end > start else {}
        sev = str(parsed.get("severity", "major")).lower()
        act = str(parsed.get("recommended_action", "rework")).lower()
        return VLMInspectionReport(
            description=str(parsed.get("description", decoded[:280])),
            severity=sev if sev in ("minor", "major", "critical") else "major",
            recommended_action=act if act in ("pass", "rework", "reject", "escalate") else "rework",
            rationale=str(parsed.get("rationale", "")),
            confidence=float(parsed.get("confidence", 0.87)),
            sop_compliance_verdict=str(parsed.get("sop_compliance_verdict", "Evaluated locally")),
            query_answer=str(parsed.get("query_answer", "")),
            vlm_backend=f"local-hf ({model_id})",
            latency_ms=latency_ms,
        )
