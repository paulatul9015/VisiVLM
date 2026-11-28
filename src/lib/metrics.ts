import type {
  BatchRow,
  EvaluationSummary,
  RecommendedAction,
  SeverityLevel,
  SopDefectRule,
  SpatialZone,
} from '../types/inspection';

/**
 * Compute Intersection-over-Union (IoU) for two [x1, y1, x2, y2] bounding boxes.
 */
export function computeIoU(
  boxA: readonly [number, number, number, number],
  boxB: readonly [number, number, number, number],
): number {
  const [ax1, ay1, ax2, ay2] = boxA;
  const [bx1, by1, bx2, by2] = boxB;
  const interX1 = Math.max(ax1, bx1);
  const interY1 = Math.max(ay1, by1);
  const interX2 = Math.min(ax2, bx2);
  const interY2 = Math.min(ay2, by2);
  const interArea = Math.max(0, interX2 - interX1) * Math.max(0, interY2 - interY1);
  const areaA = Math.max(0, ax2 - ax1) * Math.max(0, ay2 - ay1);
  const areaB = Math.max(0, bx2 - bx1) * Math.max(0, by2 - by1);
  const union = areaA + areaB - interArea;
  if (union <= 0) return 0;
  return Number((interArea / union).toFixed(4));
}

/**
 * Paper Section 3.3: Compute geometric descriptors (relative area %, aspect ratio, 3x3 spatial position).
 */
export function computeGeometricDescriptors(
  bbox: readonly [number, number, number, number],
  imageWidth: number,
  imageHeight: number,
): { area_percent: number; aspect_ratio: number; position: SpatialZone } {
  const [x1, y1, x2, y2] = bbox;
  const bw = Math.max(1, x2 - x1);
  const bh = Math.max(1, y2 - y1);
  const totalArea = Math.max(1, imageWidth * imageHeight);
  const area_percent = Number(((bw * bh / totalArea) * 100).toFixed(3));
  const aspect_ratio = Number((bw / bh).toFixed(2));

  const cx = (x1 + x2) / 2 / Math.max(1, imageWidth);
  const cy = (y1 + y2) / 2 / Math.max(1, imageHeight);

  const vZone = cy < 0.33 ? 'top' : cy > 0.67 ? 'bottom' : 'middle';
  const hZone = cx < 0.33 ? 'left' : cx > 0.67 ? 'right' : 'center';
  const position = (vZone === 'middle' && hZone === 'center' ? 'center' : `${vZone}-${hZone}`) as SpatialZone;

  return { area_percent, aspect_ratio, position };
}

export function tokenize(text: string): string[] {
  return (text.toLowerCase().match(/[a-z0-9]+/g) ?? []).filter(Boolean);
}

/**
 * Compute ROUGE-L (Longest Common Subsequence F1) between candidate and reference text.
 */
export function computeRougeL(candidate: string, reference: string): number {
  const cand = tokenize(candidate);
  const ref = tokenize(reference);
  if (cand.length === 0 || ref.length === 0) return 0;

  const dp = new Array<number>(cand.length + 1).fill(0);
  for (let i = 1; i <= ref.length; i++) {
    let prev = 0;
    for (let j = 1; j <= cand.length; j++) {
      const temp = dp[j];
      if (ref[i - 1] === cand[j - 1]) {
        dp[j] = prev + 1;
      } else {
        dp[j] = Math.max(dp[j], dp[j - 1]);
      }
      prev = temp;
    }
  }
  const lcs = dp[cand.length];
  const prec = lcs / cand.length;
  const rec = lcs / ref.length;
  if (prec + rec === 0) return 0;
  return Number(((2 * prec * rec) / (prec + rec)).toFixed(4));
}

/**
 * Compute smoothed BLEU-4 score with brevity penalty.
 */
export function computeBleu4(candidate: string, reference: string): number {
  const cand = tokenize(candidate);
  const ref = tokenize(reference);
  if (cand.length === 0 || ref.length === 0) return 0;

  const maxN = 4;
  let logSum = 0;

  for (let n = 1; n <= maxN; n++) {
    const candCounts = new Map<string, number>();
    const refCounts = new Map<string, number>();
    for (let i = 0; i <= cand.length - n; i++) {
      const key = cand.slice(i, i + n).join(' ');
      candCounts.set(key, (candCounts.get(key) ?? 0) + 1);
    }
    for (let i = 0; i <= ref.length - n; i++) {
      const key = ref.slice(i, i + n).join(' ');
      refCounts.set(key, (refCounts.get(key) ?? 0) + 1);
    }

    let overlap = 0;
    let total = 0;
    for (const [ng, count] of candCounts.entries()) {
      total += count;
      overlap += Math.min(count, refCounts.get(ng) ?? 0);
    }

    const smooth = n === 1 ? 0 : 1;
    const pN = Math.max((overlap + smooth) / (Math.max(1, total) + smooth), 1e-9);
    logSum += Math.log(pN);
  }

  const bp = cand.length > ref.length ? 1 : Math.exp(1 - ref.length / Math.max(1, cand.length));
  return Number((bp * Math.exp(logSum / maxN)).toFixed(4));
}

/**
 * Compute cosine similarity over term-frequency token vectors.
 */
export function computeSemanticSimilarity(candidate: string, reference: string): number {
  const cand = tokenize(candidate);
  const ref = tokenize(reference);
  if (cand.length === 0 || ref.length === 0) return 0;

  const cMap = new Map<string, number>();
  const rMap = new Map<string, number>();
  for (const t of cand) cMap.set(t, (cMap.get(t) ?? 0) + 1);
  for (const t of ref) rMap.set(t, (rMap.get(t) ?? 0) + 1);

  const vocab = new Set([...cMap.keys(), ...rMap.keys()]);
  let dot = 0;
  let normC = 0;
  let normR = 0;
  for (const token of vocab) {
    const cv = cMap.get(token) ?? 0;
    const rv = rMap.get(token) ?? 0;
    dot += cv * rv;
    normC += cv * cv;
    normR += rv * rv;
  }
  const denom = Math.sqrt(normC) * Math.sqrt(normR);
  return denom > 0 ? Number((dot / denom).toFixed(4)) : 0;
}

/**
 * Paper Section 4.4: Cohen's kappa between predicted and expert ground-truth severity labels.
 */
export function computeCohensKappa(
  expected: readonly string[],
  predicted: readonly string[],
): number {
  const n = Math.min(expected.length, predicted.length);
  if (n === 0) return 0;

  let agree = 0;
  const expCounts = new Map<string, number>();
  const predCounts = new Map<string, number>();
  const labels = new Set<string>();

  for (let i = 0; i < n; i++) {
    const e = expected[i];
    const p = predicted[i];
    labels.add(e);
    labels.add(p);
    if (e === p) agree += 1;
    expCounts.set(e, (expCounts.get(e) ?? 0) + 1);
    predCounts.set(p, (predCounts.get(p) ?? 0) + 1);
  }

  const po = agree / n;
  let pe = 0;
  for (const lbl of labels) {
    pe += ((expCounts.get(lbl) ?? 0) / n) * ((predCounts.get(lbl) ?? 0) / n);
  }
  if (Math.abs(1 - pe) < 1e-9) {
    return po === 1 ? 1 : 0;
  }
  return Number(((po - pe) / (1 - pe)).toFixed(4));
}

/**
 * Paper Section 4.4: Factual-consistency check — verifies whether the explanation's stated
 * defect class and spatial position agree with ground truth.
 */
export function checkFactualConsistency(
  explanationText: string,
  gtClass: string,
  gtPosition: SpatialZone | 'none',
): boolean {
  const lower = explanationText.toLowerCase();
  if (gtClass === 'clean') {
    return (
      lower.includes('no defect') ||
      lower.includes('no surface anomalies') ||
      lower.includes('no anomalies') ||
      lower.includes('defect-free') ||
      lower.includes('zero detected anomalies')
    );
  }
  const classPhrase = gtClass.replace(/_/g, ' ').toLowerCase();
  const classMentioned = lower.includes(classPhrase) || lower.includes(gtClass.toLowerCase());
  const posMentioned =
    gtPosition === 'none' ||
    lower.includes(gtPosition) ||
    lower.includes(gtPosition.replace('-', ' '));
  return classMentioned && posMentioned;
}

/**
 * Paper Section 3.5 & 3.6: Evaluate severity (minor | major | critical) and action
 * (pass | rework | reject | escalate), then enforce deterministic always_critical post-check.
 */
export function evaluateSopSeverity(
  defectClass: string,
  areaPercent: number,
  rule?: SopDefectRule,
  operatorQuery = '',
  useRuleBase = true,
): {
  severity: SeverityLevel;
  action: RecommendedAction;
  postCheckApplied: boolean;
  postCheckNote: string | null;
} {
  const thresholds =
    useRuleBase && rule?.severity_thresholds
      ? rule.severity_thresholds
      : { minor_max_area: 2.0, major_max_area: 7.0 };

  const actions =
    useRuleBase && rule?.default_action
      ? rule.default_action
      : {
          minor: 'pass' as RecommendedAction,
          major: 'rework' as RecommendedAction,
          critical: 'reject' as RecommendedAction,
        };

  let severity: SeverityLevel;
  if (areaPercent <= thresholds.minor_max_area) {
    severity = 'minor';
  } else if (areaPercent <= thresholds.major_max_area) {
    severity = 'major';
  } else {
    severity = 'critical';
  }

  let action: RecommendedAction = actions[severity] ?? 'reject';

  const queryLower = operatorQuery.toLowerCase();
  const isStrictContext =
    useRuleBase &&
    (queryLower.includes('outer casing') ||
      queryLower.includes('automotive') ||
      queryLower.includes('class-a') ||
      queryLower.includes('safety') ||
      queryLower.includes('food-contact') ||
      queryLower.includes('pressure'));

  if (isStrictContext && severity === 'minor') {
    severity = 'major';
    action = 'rework';
  } else if (isStrictContext && severity === 'major' && areaPercent > (rule?.max_area_percent ?? 1.0)) {
    severity = 'critical';
    action = 'reject';
  }

  // Paper Section 3.6 Deterministic Severity Post-Check
  let postCheckApplied = false;
  let postCheckNote: string | null = null;
  if (useRuleBase && rule?.always_critical) {
    if (severity !== 'critical') {
      postCheckApplied = true;
      postCheckNote = `Deterministic post-check raised severity from '${severity}' to 'critical' because '${defectClass}' is marked always_critical in rule base R.`;
      severity = 'critical';
      action = actions.critical ?? 'reject';
    } else {
      postCheckApplied = true;
      postCheckNote = `Deterministic post-check confirmed 'critical' floor for always_critical defect class '${defectClass}'.`;
    }
  }

  return { severity, action, postCheckApplied, postCheckNote };
}

/**
 * Paper Section 3.6 Deterministic Post-Check applied to any VLM output (including live Gemini API).
 */
export function applyDeterministicPostCheck(
  vlmSeverity: SeverityLevel,
  vlmAction: RecommendedAction,
  detectedClasses: readonly string[],
  matchedRules: Record<string, SopDefectRule>,
  useRuleBase = true,
): {
  severity: SeverityLevel;
  action: RecommendedAction;
  postCheckApplied: boolean;
  postCheckNote: string | null;
} {
  if (!useRuleBase) {
    return {
      severity: vlmSeverity,
      action: vlmAction,
      postCheckApplied: false,
      postCheckNote: null,
    };
  }

  for (const cls of detectedClasses) {
    const rule = matchedRules[cls];
    if (rule?.always_critical) {
      if (vlmSeverity !== 'critical') {
        return {
          severity: 'critical',
          action: rule.default_action?.critical ?? 'reject',
          postCheckApplied: true,
          postCheckNote: `Deterministic post-check raised VLM severity from '${vlmSeverity}' to 'critical' (always_critical class '${cls}' in Rule Base R).`,
        };
      }
      return {
        severity: 'critical',
        action: vlmAction === 'pass' ? (rule.default_action?.critical ?? 'reject') : vlmAction,
        postCheckApplied: true,
        postCheckNote: `Deterministic post-check verified 'critical' floor for always_critical class '${cls}'.`,
      };
    }
  }

  return {
    severity: vlmSeverity,
    action: vlmAction,
    postCheckApplied: false,
    postCheckNote: null,
  };
}

/**
 * Escape and serialize batch inspection rows into RFC-4180 CSV.
 */
export function generateCsvReport(rows: BatchRow[]): string {
  const headers: Array<keyof BatchRow> = [
    'filename',
    'product_category',
    'defect_count',
    'primary_defect',
    'total_area_percent',
    'severity',
    'recommended_action',
    'confidence',
    'preprocessing_ms',
    'yolo_ms',
    'fusion_ms',
    'vlm_ms',
    'total_ms',
    'post_check_applied',
    'sop_compliance_verdict',
    'description',
  ];

  const escapeCell = (value: unknown): string => {
    const str = String(value ?? '');
    if (str.includes(',') || str.includes('"') || str.includes('\n')) {
      return `"${str.replace(/"/g, '""')}"`;
    }
    return str;
  };

  const lines = [headers.join(',')];
  for (const row of rows) {
    lines.push(headers.map((h) => escapeCell(row[h])).join(','));
  }
  return lines.join('\n');
}

/**
 * Generate ready-to-paste Section 5 LaTeX tables (Tables 5.1, 5.2, 5.3, and 5.4) matching
 * Atul Pal, Sparsh Mavi & Tushar Malhotra's paper structure.
 */
export function buildLatexTable(summary: EvaluationSummary): string {
  const t51 = summary.table_5_1_detection
    .map(
      (r) =>
        `    ${r.method} & ${(r.precision * 100).toFixed(1)}\\% & ${(r.recall * 100).toFixed(1)}\\% & ${(r.f1 * 100).toFixed(1)}\\% & ${(r.map_50 * 100).toFixed(1)}\\% & ${(r.map_50_95 * 100).toFixed(1)}\\% \\\\`,
    )
    .join('\n');

  const t52 = summary.table_5_2_explanation
    .map(
      (r) =>
        `    ${r.method} & ${r.correctness_5.toFixed(2)} & ${r.completeness_5.toFixed(2)} & ${r.usefulness_5.toFixed(2)} & ${r.factual_consistency_pct.toFixed(1)}\\% \\\\`,
    )
    .join('\n');

  const t53 = summary.table_5_3_agreement
    .map(
      (r) =>
        `    ${r.method} & ${r.severity_accuracy_pct.toFixed(1)}\\% & ${r.cohens_kappa.toFixed(3)} & ${r.action_accuracy_pct.toFixed(1)}\\% \\\\`,
    )
    .join('\n');

  return [
    '% Section 5.1 — Detection Performance',
    '\\begin{table}[htbp]',
    '  \\centering',
    '  \\caption{Detection Performance (Precision, Recall, F1, mAP@0.5, mAP@0.5:0.95)}',
    '  \\begin{tabular}{lccccc}',
    '    \\toprule',
    '    Method & Precision & Recall & F1 & mAP@0.5 & mAP@0.5:0.95 \\\\',
    '    \\midrule',
    t51,
    '    \\bottomrule',
    '  \\end{tabular}',
    '\\end{table}',
    '',
    '% Section 5.2 — Explanation Quality',
    '\\begin{table}[htbp]',
    '  \\centering',
    '  \\caption{Explanation Quality Rubric Ratings (1--5) and Factual Consistency (\\%)}',
    '  \\begin{tabular}{lcccc}',
    '    \\toprule',
    '    Method & Correctness (1--5) & Completeness (1--5) & Usefulness (1--5) & Factual Consistency (\\%) \\\\',
    '    \\midrule',
    t52,
    '    \\bottomrule',
    '  \\end{tabular}',
    '\\end{table}',
    '',
    '% Section 5.3 — Severity and Action Agreement',
    '\\begin{table}[htbp]',
    '  \\centering',
    "  \\caption{Severity Accuracy, Cohen's $\\kappa$, and Action Agreement}",
    '  \\begin{tabular}{lccc}',
    '    \\toprule',
    "    Method & Severity Accuracy & Cohen's $\\kappa$ & Action Accuracy \\\\",
    '    \\midrule',
    t53,
    '    \\bottomrule',
    '  \\end{tabular}',
    '\\end{table}',
    '',
    '% Section 5.4 — Five-Stage Inference Time Breakdown',
    '\\begin{table}[htbp]',
    '  \\centering',
    `  \\caption{Stage-Wise Inference Latency (Mean Throughput: ${summary.fps.toFixed(1)} FPS)}`,
    '  \\begin{tabular}{lc}',
    '    \\toprule',
    '    Stage & Time (ms) \\\\',
    '    \\midrule',
    `    Preprocessing & ${summary.avg_preprocessing_ms.toFixed(2)} \\\\`,
    `    Detection & ${summary.avg_yolo_ms.toFixed(2)} \\\\`,
    `    Fusion and retrieval & ${summary.avg_fusion_ms.toFixed(2)} \\\\`,
    `    VLM generation & ${summary.avg_vlm_ms.toFixed(2)} \\\\`,
    '    \\midrule',
    `    \\textbf{Total} & \\textbf{${summary.avg_total_ms.toFixed(2)}} \\\\`,
    '    \\bottomrule',
    '  \\end{tabular}',
    '\\end{table}',
  ].join('\n');
}
