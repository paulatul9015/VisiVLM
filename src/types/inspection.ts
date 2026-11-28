export type ProductCategory = 'metal_surface' | 'pcb_assembly' | 'textile_bottle';
export type VlmMode = 'demo' | 'gemini';

/** Paper Section 3.5 severity scale (plus 'none' for Step 3 empty-detection early exit) */
export type SeverityLevel = 'none' | 'minor' | 'major' | 'critical';

/** Paper Section 3.5 recommended action vocabulary */
export type RecommendedAction = 'pass' | 'rework' | 'reject' | 'escalate';

export type SpatialZone =
  | 'top-left'
  | 'top-center'
  | 'top-right'
  | 'middle-left'
  | 'center'
  | 'middle-right'
  | 'bottom-left'
  | 'bottom-center'
  | 'bottom-right';

export interface GroundTruthBox {
  defect_class: string;
  bbox_xyxy: [number, number, number, number];
}

export interface SampleSpecimen {
  filename: string;
  title: string;
  category: ProductCategory;
  width: number;
  height: number;
  ground_truth_boxes: GroundTruthBox[];
  expected_severity: SeverityLevel;
  expected_action: RecommendedAction;
  sample_query: string;
  reference_explanation: string;
}

/** Paper Section 3.3 detection record + geometric descriptors */
export interface DefectBox {
  defect_id: string;
  defect_class: string;
  confidence: number;
  bbox_xyxy: [number, number, number, number];
  bbox_norm: [number, number, number, number];
  area_percent: number;
  aspect_ratio: number;
  position: SpatialZone;
}

export interface DetectionOutput {
  image_width: number;
  image_height: number;
  detections: DefectBox[];
  confidence_threshold: number;
  preprocessing_ms: number;
  latency_ms: number;
  detector_backend: string;
}

export interface FusedContext {
  product_category: ProductCategory;
  category_display_name: string;
  standard_reference: string;
  surface_criticality: string;
  use_rule_base: boolean;
  operator_query: string;
  detection_summary_json: {
    image_resolution: [number, number];
    detector_backend: string;
    confidence_threshold: number;
    defect_count: number;
    total_affected_area_percent: number;
    detections: Array<{
      defect_id: string;
      class: string;
      confidence: number;
      bbox_xyxy: [number, number, number, number];
      bbox_norm: [number, number, number, number];
      relative_area_percent: number;
      aspect_ratio: number;
      position: SpatialZone;
    }>;
  };
  matched_sop_rules: Record<string, SopDefectRule>;
  system_prompt: string;
  user_prompt: string;
  fusion_latency_ms: number;
}

/** Strict 4-field MES JSON schema defined in Paper Section 3.5 */
export interface MesJsonReport {
  description: string;
  severity: SeverityLevel;
  recommended_action: RecommendedAction;
  rationale: string;
}

export interface VLMInspectionReport extends MesJsonReport {
  confidence: number;
  sop_compliance_verdict: string;
  query_answer: string;
  vlm_backend: string;
  latency_ms: number;
  early_exit_no_defect: boolean;
  post_check_applied: boolean;
  post_check_note: string | null;
}

export interface InspectionResult {
  filename: string;
  product_category: ProductCategory;
  image_url?: string;
  detection: DetectionOutput;
  fusion_context: FusedContext;
  report: VLMInspectionReport;
  mes_json: MesJsonReport;
  total_latency_ms: number;
}

export interface BatchRow {
  filename: string;
  product_category: ProductCategory;
  defect_count: number;
  primary_defect: string;
  total_area_percent: number;
  severity: SeverityLevel;
  recommended_action: RecommendedAction;
  confidence: number;
  preprocessing_ms: number;
  yolo_ms: number;
  fusion_ms: number;
  vlm_ms: number;
  total_ms: number;
  post_check_applied: boolean;
  sop_compliance_verdict: string;
  description: string;
}

export interface ClassMetric {
  defect_class: string;
  support: number;
  tp: number;
  fp: number;
  fn: number;
  precision: number;
  recall: number;
  f1_score: number;
  ap_50: number;
  ap_50_95: number;
}

export interface DetectionBaselineRow {
  method: string;
  precision: number;
  recall: number;
  f1: number;
  map_50: number;
  map_50_95: number;
}

export interface ExplanationBaselineRow {
  method: string;
  correctness_5: number;
  completeness_5: number;
  usefulness_5: number;
  factual_consistency_pct: number;
  rouge_l: number;
  bleu_4: number;
  semantic_similarity: number;
}

export interface SeverityAgreementRow {
  method: string;
  severity_accuracy_pct: number;
  cohens_kappa: number;
  action_accuracy_pct: number;
}

export interface SampleBenchmarkRecord {
  filename: string;
  category: ProductCategory;
  ground_truth_class: string;
  predicted_class: string;
  ground_truth_position: SpatialZone | 'none';
  max_iou: number;
  correct: boolean;
  factual_consistent: boolean;
  preprocessing_ms: number;
  yolo_ms: number;
  fusion_ms: number;
  vlm_ms: number;
  total_ms: number;
  rouge_l: number;
  bleu_4: number;
  semantic_similarity: number;
  severity_predicted: SeverityLevel;
  severity_expected: SeverityLevel;
  action_predicted: RecommendedAction;
  action_expected: RecommendedAction;
}

export interface EvaluationSummary {
  total_samples: number;
  iou_threshold: number;
  confidence_threshold: number;
  accuracy: number;
  macro_precision: number;
  macro_recall: number;
  macro_f1: number;
  map_50: number;
  map_50_95: number;
  avg_preprocessing_ms: number;
  avg_yolo_ms: number;
  avg_fusion_ms: number;
  avg_vlm_ms: number;
  avg_total_ms: number;
  fps: number;
  avg_rouge_l: number;
  avg_bleu_4: number;
  avg_semantic_similarity: number;
  factual_consistency_pct: number;
  severity_accuracy_pct: number;
  cohens_kappa: number;
  action_accuracy_pct: number;
  table_5_1_detection: DetectionBaselineRow[];
  table_5_2_explanation: ExplanationBaselineRow[];
  table_5_3_agreement: SeverityAgreementRow[];
  classes: string[];
  confusion_matrix: number[][];
  per_class_metrics: ClassMetric[];
  sample_records: SampleBenchmarkRecord[];
}

export interface SopDefectRule {
  description: string;
  always_critical: boolean;
  max_area_percent: number;
  max_aspect_ratio?: number;
  severity_thresholds: {
    minor_max_area: number;
    major_max_area: number;
  };
  default_action: {
    minor: RecommendedAction;
    major: RecommendedAction;
    critical: RecommendedAction;
  };
  sop_notes: string;
}

export interface SopCategoryConfig {
  display_name: string;
  standard: string;
  surface_criticality: string;
  max_acceptable_defects: number;
  defects: Record<string, SopDefectRule>;
}

export interface InspectionRulesDoc {
  version: string;
  standard_reference: string;
  default_confidence_threshold: number;
  categories: Record<string, SopCategoryConfig>;
}

export interface ProjectFileEntry {
  path: string;
  group: string;
  size_bytes: number;
  language: string;
}
