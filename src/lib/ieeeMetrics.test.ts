import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import {
  buildIeeeLatexTables,
  computeHallucinationAndOmission,
  computeQuadraticallyWeightedKappa,
  extractClosedClassMentions,
  runAlgorithm1Verifier,
  runIeeeBenchmarkProtocol,
  serializeZoneAndArea,
  type NeuBenchmarkManifest,
} from './ieeeMetrics';

test('Eq. (3) serializeZoneAndArea computes relative area and 3x3 IEEE zone labels', () => {
  const center = serializeZoneAndArea([80, 80, 120, 120], 200, 200);
  assert.equal(center.zone, 'centre');
  assert.equal(center.area_percent, 4);

  const upperLeft = serializeZoneAndArea([10, 10, 30, 30], 200, 200);
  assert.equal(upperLeft.zone, 'upper left');
  assert.equal(upperLeft.area_percent, 1);
});

test('Eq. (7) computeQuadraticallyWeightedKappa handles perfect and ordinal partial agreement', () => {
  assert.equal(computeQuadraticallyWeightedKappa([0, 1, 2, 3], [0, 1, 2, 3], 4), 1);
  const nearAgreement = computeQuadraticallyWeightedKappa([0, 1, 2, 3, 2, 3], [0, 1, 2, 2, 2, 3], 4);
  const farDisagreement = computeQuadraticallyWeightedKappa([0, 1, 2, 3, 2, 3], [3, 3, 0, 0, 0, 1], 4);
  assert.ok(nearAgreement > 0.8);
  assert.ok(farDisagreement < nearAgreement);
});

test('Eq. (9) computeHallucinationAndOmission measures unsupported mentions and omissions accurately', () => {
  const mentions = extractClosedClassMentions('Observed scratches and crazing on metal.');
  assert.ok(mentions.has('scratches'));
  assert.ok(mentions.has('crazing'));

  const res = computeHallucinationAndOmission([
    { generatedClasses: new Set(['scratches', 'crazing']), groundTruthClasses: new Set(['scratches']) },
    { generatedClasses: new Set([]), groundTruthClasses: new Set(['inclusion']) },
  ]);
  assert.equal(res.hr, 0.5); // 1 hallucination / 2 generated mentions
  assert.equal(res.or, 0.5); // 1 omission / 2 ground-truth defects
});

test('Algorithm 1 Verifier catches hallucinated classes and enforces always_critical rule R-STEEL-01', () => {
  const rules = {
    crazing: { rule_id: 'R-STEEL-01', always_critical: true, minor_max_area: 0, major_max_area: 0, text: 'Crazing' },
    inclusion: { rule_id: 'R-STEEL-02', always_critical: false, minor_max_area: 0.8, major_max_area: 2.4, text: 'Inclusion' },
    patches: { rule_id: 'R-STEEL-03', always_critical: false, minor_max_area: 1.2, major_max_area: 3.5, text: 'Patches' },
    pitted_surface: { rule_id: 'R-STEEL-04', always_critical: false, minor_max_area: 1.0, major_max_area: 2.8, text: 'Pitted' },
    rolled_in_scale: { rule_id: 'R-STEEL-05', always_critical: false, minor_max_area: 1.0, major_max_area: 3.0, text: 'Scale' },
    scratches: { rule_id: 'R-STEEL-06', always_critical: false, minor_max_area: 0.9, major_max_area: 2.5, text: 'Scratches' },
  };
  const verified = runAlgorithm1Verifier({
    description: 'Detected crazing and extra patches on steel.',
    severity: 1,
    action: 'accept',
    ruleCited: null,
    detections: [
      {
        defect_class: 'crazing',
        bbox_xyxy: [20, 20, 40, 40],
        confidence: 0.9,
        area_percent: 1.0,
        zone: 'upper left',
      },
    ],
    rules,
  });
  assert.equal(verified.flagged, true);
  assert.equal(verified.regenerated, true);
  assert.equal(verified.severity, 3);
  assert.equal(verified.action, 'reject');
  assert.equal(verified.ruleCited, 'R-STEEL-01');
  assert.ok(!extractClosedClassMentions(verified.description).has('patches'));
});

test('Full IEEE B1-B4 benchmark protocol validates RQ1 (HR drop) and RQ2 (kappa_w gain)', () => {
  const manifestPath = path.resolve(process.cwd(), 'data', 'neu_det_benchmark', 'manifest.json');
  if (!fs.existsSync(manifestPath)) return;
  const manifest = JSON.parse(fs.readFileSync(manifestPath, 'utf-8')) as NeuBenchmarkManifest;
  const res = runIeeeBenchmarkProtocol(manifest);

  assert.equal(res.dataset_summary.explanation_set_size, 60);
  assert.equal(res.table_vii_configs.length, 4);
  const b2 = res.table_vii_configs.find((c) => c.config === 'B2')!;
  const b3 = res.table_vii_configs.find((c) => c.config === 'B3')!;
  const b4 = res.table_vii_configs.find((c) => c.config === 'B4')!;

  assert.ok(b3.hr_pct < b2.hr_pct, 'RQ1: Grounding (B3) must reduce hallucination vs VLM alone (B2)');
  assert.ok(b4.hr_pct <= b3.hr_pct, 'Verifier (B4) must not increase hallucination vs B3');
  assert.ok(b4.severity_kappa_w > b3.severity_kappa_w, 'RQ2: Rule conditioning (B4) must improve kappa_w vs B3');

  const latex = buildIeeeLatexTables(res);
  assert.ok(latex.includes('mAP@.5:.95'));
  assert.ok(latex.includes('B4'));
});
