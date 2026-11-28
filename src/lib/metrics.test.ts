import test from 'node:test';
import assert from 'node:assert/strict';
import {
  applyDeterministicPostCheck,
  buildLatexTable,
  checkFactualConsistency,
  computeBleu4,
  computeCohensKappa,
  computeGeometricDescriptors,
  computeIoU,
  computeRougeL,
  computeSemanticSimilarity,
  evaluateSopSeverity,
  generateCsvReport,
} from './metrics';
import type { EvaluationSummary, SopDefectRule } from '../types/inspection';

test('computeIoU handles exact overlap, partial overlap, and disjoint boxes', () => {
  assert.equal(computeIoU([10, 10, 50, 50], [10, 10, 50, 50]), 1);
  assert.equal(computeIoU([0, 0, 10, 10], [20, 20, 30, 30]), 0);
  assert.equal(computeIoU([0, 0, 20, 20], [10, 0, 30, 20]), 0.3333);
});

test('computeGeometricDescriptors calculates relative area, aspect ratio, and 3x3 spatial zone', () => {
  const centerBox = computeGeometricDescriptors([190, 110, 290, 210], 480, 320);
  assert.equal(centerBox.position, 'center');
  assert.equal(centerBox.aspect_ratio, 1);
  assert.ok(centerBox.area_percent > 6 && centerBox.area_percent < 7);

  const topLeftWide = computeGeometricDescriptors([10, 10, 110, 60], 480, 320);
  assert.equal(topLeftWide.position, 'top-left');
  assert.equal(topLeftWide.aspect_ratio, 2);
});

test('computeCohensKappa returns 1.0 for perfect agreement and lower for partial agreement', () => {
  assert.equal(computeCohensKappa(['minor', 'major', 'critical'], ['minor', 'major', 'critical']), 1);
  const partial = computeCohensKappa(
    ['critical', 'critical', 'major', 'minor'],
    ['critical', 'major', 'major', 'minor'],
  );
  assert.ok(partial > 0.5 && partial < 0.9);
});

test('checkFactualConsistency verifies defect class and spatial position agreement', () => {
  assert.equal(
    checkFactualConsistency(
      'Localized crack in the center region of the metal casting.',
      'crack',
      'center',
    ),
    true,
  );
  assert.equal(
    checkFactualConsistency(
      'Localized dent in the top-left corner of the part.',
      'crack',
      'center',
    ),
    false,
  );
  assert.equal(
    checkFactualConsistency('No defect detected across the clean frame.', 'clean', 'none'),
    true,
  );
});

test('deterministic post-check (Section 3.6) forces critical grade for always_critical classes', () => {
  const crackRule: SopDefectRule = {
    description: 'Surface crack',
    always_critical: true,
    max_area_percent: 0,
    severity_thresholds: { minor_max_area: 0.05, major_max_area: 0.2 },
    default_action: { minor: 'escalate', major: 'reject', critical: 'reject' },
    sop_notes: 'Zero tolerance',
  };

  const checked = applyDeterministicPostCheck('minor', 'pass', ['crack'], { crack: crackRule }, true);
  assert.equal(checked.severity, 'critical');
  assert.equal(checked.action, 'reject');
  assert.equal(checked.postCheckApplied, true);

  const ablated = applyDeterministicPostCheck('minor', 'pass', ['crack'], { crack: crackRule }, false);
  assert.equal(ablated.severity, 'minor');
  assert.equal(ablated.postCheckApplied, false);
});

test('evaluateSopSeverity maps minor/major/critical and escalates strict queries', () => {
  const scratchRule: SopDefectRule = {
    description: 'Linear scratch',
    always_critical: false,
    max_area_percent: 0.8,
    severity_thresholds: { minor_max_area: 1.0, major_max_area: 6.0 },
    default_action: { minor: 'pass', major: 'rework', critical: 'reject' },
    sop_notes: 'Class-A zero tolerance',
  };

  const normal = evaluateSopSeverity('scratch', 0.4, scratchRule, 'Standard internal bracket check', true);
  assert.equal(normal.severity, 'minor');
  assert.equal(normal.action, 'pass');

  const strict = evaluateSopSeverity(
    'scratch',
    2.5,
    scratchRule,
    'Is this scratch acceptable for an automotive outer casing?',
    true,
  );
  assert.equal(strict.severity, 'critical');
  assert.equal(strict.action, 'reject');
});

test('explanation metrics, CSV export, and Section 5 LaTeX tables work accurately', () => {
  const ref = 'Localized crack in center region exceeding tolerance.';
  const cand = 'Localized crack in center region exceeding tolerance.';
  assert.ok(computeRougeL(cand, ref) > 0.99);
  assert.ok(computeBleu4(cand, ref) > 0.99);
  assert.ok(computeSemanticSimilarity(cand, ref) > 0.99);

  const csv = generateCsvReport([
    {
      filename: 'metal_crack_01.png',
      product_category: 'metal_surface',
      defect_count: 1,
      primary_defect: 'crack',
      total_area_percent: 12.77,
      severity: 'critical',
      recommended_action: 'reject',
      confidence: 0.95,
      preprocessing_ms: 3.1,
      yolo_ms: 17.4,
      fusion_ms: 1.4,
      vlm_ms: 50.7,
      total_ms: 72.6,
      post_check_applied: true,
      sop_compliance_verdict: 'NON-COMPLIANT, quarantine',
      description: 'Fatigue "crack" in center',
    },
  ]);
  assert.ok(csv.includes('"NON-COMPLIANT, quarantine"'));
  assert.ok(csv.includes('"Fatigue ""crack"" in center"'));

  const mockSummary: EvaluationSummary = {
    total_samples: 10,
    iou_threshold: 0.5,
    confidence_threshold: 0.25,
    accuracy: 1,
    macro_precision: 1,
    macro_recall: 1,
    macro_f1: 1,
    map_50: 1,
    map_50_95: 0.85,
    avg_preprocessing_ms: 3.2,
    avg_yolo_ms: 16.9,
    avg_fusion_ms: 1.4,
    avg_vlm_ms: 41.2,
    avg_total_ms: 62.7,
    fps: 15.9,
    avg_rouge_l: 0.55,
    avg_bleu_4: 0.38,
    avg_semantic_similarity: 0.72,
    factual_consistency_pct: 100,
    severity_accuracy_pct: 100,
    cohens_kappa: 1,
    action_accuracy_pct: 100,
    table_5_1_detection: [
      { method: 'Detector only', precision: 1, recall: 1, f1: 1, map_50: 1, map_50_95: 0.85 },
      { method: 'Proposed pipeline', precision: 1, recall: 1, f1: 1, map_50: 1, map_50_95: 0.85 },
    ],
    table_5_2_explanation: [
      {
        method: 'Proposed, full',
        correctness_5: 4.8,
        completeness_5: 4.7,
        usefulness_5: 4.9,
        factual_consistency_pct: 100,
        rouge_l: 0.55,
        bleu_4: 0.38,
        semantic_similarity: 0.72,
      },
    ],
    table_5_3_agreement: [
      { method: 'Proposed, full', severity_accuracy_pct: 100, cohens_kappa: 1, action_accuracy_pct: 100 },
    ],
    classes: ['crack'],
    confusion_matrix: [[2]],
    per_class_metrics: [
      {
        defect_class: 'crack',
        support: 2,
        tp: 2,
        fp: 0,
        fn: 0,
        precision: 1,
        recall: 1,
        f1_score: 1,
        ap_50: 1,
        ap_50_95: 0.85,
      },
    ],
    sample_records: [],
  };

  const tex = buildLatexTable(mockSummary);
  assert.ok(tex.includes('Section 5.1'));
  assert.ok(tex.includes('Section 5.2'));
  assert.ok(tex.includes('Section 5.3'));
  assert.ok(tex.includes('Section 5.4'));
  assert.ok(tex.includes('mAP@0.5:0.95'));
  assert.ok(tex.includes("Cohen's"));
});
