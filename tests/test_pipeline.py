"""Unit & Integration Tests aligned with Paper Sections 3–5 (pytest & python -m unittest)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from app.services import InspectionService
from core.detector import YOLODefectDetector, compute_geometric_descriptors
from core.evaluator import (
    BenchmarkEvaluator,
    check_factual_consistency,
    compute_bleu,
    compute_cohens_kappa,
    compute_iou,
    compute_rouge_l,
    compute_semantic_similarity,
)
from core.fusion import MultimodalFusionEngine
from core.report_generator import ReportGenerator
from core.vlm_engine import VLMEngine
from scripts.generate_sample_data import generate_dataset


class TestIndustrialDefectPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp_dir = tempfile.TemporaryDirectory()
        cls.samples_dir = Path(cls.tmp_dir.name) / "samples"
        cls.manifest = generate_dataset(cls.samples_dir)
        cls.gt_path = cls.samples_dir / "ground_truth.json"

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp_dir.cleanup()

    def test_sample_generator_and_geometric_descriptors(self) -> None:
        self.assertTrue(self.gt_path.exists())
        self.assertEqual(len(self.manifest["samples"]), 10)
        area, ratio, pos = compute_geometric_descriptors([190, 110, 290, 210], 480, 320)
        self.assertEqual(pos, "center")
        self.assertEqual(ratio, 1.0)
        self.assertGreater(area, 6.0)

    def test_early_exit_no_defect_step_3(self) -> None:
        detector = YOLODefectDetector(demo_mode=True, samples_gt_path=str(self.gt_path))
        fusion = MultimodalFusionEngine()
        vlm = VLMEngine(mode="demo")
        clean_bytes = (self.samples_dir / "metal_clean_01.png").read_bytes()
        det = detector.detect(clean_bytes, filename="metal_clean_01.png", product_category="metal_surface")
        self.assertEqual(len(det.detections), 0)
        fused = fusion.fuse(det, "metal_surface")
        rep = vlm.analyze(fused, det, clean_bytes)
        self.assertTrue(rep.early_exit_no_defect)
        self.assertEqual(rep.severity, "none")
        self.assertEqual(rep.recommended_action, "pass")
        self.assertEqual(rep.latency_ms, 0.0)

    def test_deterministic_severity_post_check_section_3_6(self) -> None:
        detector = YOLODefectDetector(demo_mode=True, samples_gt_path=str(self.gt_path))
        fusion = MultimodalFusionEngine()
        vlm = VLMEngine(mode="demo")
        crack_bytes = (self.samples_dir / "metal_crack_01.png").read_bytes()
        det = detector.detect(crack_bytes, filename="metal_crack_01.png", product_category="metal_surface")
        fused = fusion.fuse(det, "metal_surface", use_rule_base=True)
        rep = vlm.analyze(fused, det, crack_bytes)
        self.assertEqual(rep.severity, "critical")
        self.assertEqual(rep.recommended_action, "reject")
        self.assertTrue(rep.post_check_applied)
        mes = rep.to_mes_json()
        self.assertEqual(set(mes.keys()), {"description", "severity", "recommended_action", "rationale"})

    def test_evaluator_section_5_tables_and_metrics(self) -> None:
        self.assertAlmostEqual(compute_iou([0, 0, 10, 10], [0, 0, 10, 10]), 1.0)
        self.assertEqual(compute_cohens_kappa(["minor", "critical"], ["minor", "critical"]), 1.0)
        self.assertTrue(check_factual_consistency("Localized crack in center region.", "crack", "center"))
        self.assertGreater(compute_rouge_l("metal surface scratch", "metal surface scratch"), 0.9)
        self.assertGreater(compute_bleu("surface crack detected on metal", "surface crack detected on metal"), 0.8)
        self.assertGreater(compute_semantic_similarity("pcb missing component", "missing pcb component"), 0.9)

        evaluator = BenchmarkEvaluator(samples_dir=self.samples_dir)
        summary = evaluator.run_benchmark(iou_threshold=0.50, conf_threshold=0.25)
        self.assertEqual(summary.total_samples, 10)
        self.assertGreaterEqual(summary.map_50, 0.9)
        self.assertGreater(summary.map_50_95, 0.5)
        self.assertGreater(summary.fps, 0.0)
        self.assertEqual(len(summary.table_5_1_detection), 2)
        self.assertEqual(len(summary.table_5_2_explanation), 3)
        self.assertEqual(len(summary.table_5_3_agreement), 2)

    def test_report_generator_csv_and_pdf(self) -> None:
        service = InspectionService(samples_dir=self.samples_dir, vlm_mode="demo")
        img = (self.samples_dir / "pcb_missing_ic_01.png").read_bytes()
        res = service.inspect_single(img, "pcb_missing_ic_01.png", "pcb_assembly", "Check IPC-A-610")
        row = service.summarize_for_export(res)
        reporter = ReportGenerator()
        self.assertIn("missing_component", reporter.generate_csv([row]))
        self.assertTrue(reporter.generate_pdf([row]).startswith(b"%PDF-"))


if __name__ == "__main__":
    unittest.main()
