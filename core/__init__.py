"""Core modules for the Multi-Modal Vision-Language Industrial Defect Inspection pipeline."""

from core.detector import DefectBox, DetectionOutput, YOLODefectDetector
from core.fusion import FusedContext, MultimodalFusionEngine
from core.vlm_engine import VLMInspectionReport, VLMEngine
from core.evaluator import BenchmarkEvaluator, EvaluationSummary
from core.report_generator import ReportGenerator

__all__ = [
    "DefectBox",
    "DetectionOutput",
    "YOLODefectDetector",
    "FusedContext",
    "MultimodalFusionEngine",
    "VLMInspectionReport",
    "VLMEngine",
    "BenchmarkEvaluator",
    "EvaluationSummary",
    "ReportGenerator",
]
