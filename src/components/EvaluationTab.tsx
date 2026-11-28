import { useEffect, useRef, useState } from 'react';
import { Check, Copy, Download, Play } from 'lucide-react';
import { buildLatexTable } from '../lib/metrics';
import type { EvaluationSummary } from '../types/inspection';
import { IeeeFilledPanel } from './IeeeFilledPanel';

export function EvaluationTab() {
  const [evalView, setEvalView] = useState<'ieee' | 'section5'>('ieee');
  const [iouThreshold, setIouThreshold] = useState<number>(0.5);
  const [confidenceThreshold, setConfidenceThreshold] = useState<number>(0.25);
  const [summary, setSummary] = useState<EvaluationSummary | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [copiedLatex, setCopiedLatex] = useState(false);
  const [showLatex, setShowLatex] = useState(false);

  const runBenchmark = async (iou = iouThreshold, conf = confidenceThreshold) => {
    setError(null);
    setLoading(true);
    try {
      const resp = await fetch('/api/evaluate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ iouThreshold: iou, confidenceThreshold: conf }),
      });
      const data = await resp.json();
      if (!resp.ok) {
        throw new Error(data.error || `Benchmark failed (${resp.status})`);
      }
      setSummary(data as EvaluationSummary);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to run benchmark suite.');
    } finally {
      setLoading(false);
    }
  };

  const didInitRef = useRef(false);
  useEffect(() => {
    if (!didInitRef.current) {
      didInitRef.current = true;
      void runBenchmark(0.5, 0.25);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const handleCopyLatex = async () => {
    if (!summary) return;
    await navigator.clipboard.writeText(buildLatexTable(summary));
    setCopiedLatex(true);
    setTimeout(() => setCopiedLatex(false), 2000);
  };

  const handleExportJson = () => {
    if (!summary) return;
    const blob = new Blob([JSON.stringify(summary, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'paper_section5_benchmark_metrics.json';
    a.click();
    URL.revokeObjectURL(url);
  };

  const maxCmVal = summary ? Math.max(1, ...summary.confusion_matrix.flat()) : 1;

  return (
    <div className="space-y-6">
      {/* Sub-view Switcher: IEEE Filled Paper Tables vs. Interactive Section 5 Suite */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-200 pb-3">
        <div className="inline-flex rounded-md border border-slate-200 bg-white p-0.5">
          <button
            type="button"
            onClick={() => setEvalView('ieee')}
            className={`rounded px-3 py-1.5 text-xs font-medium whitespace-nowrap transition-colors ${
              evalView === 'ieee'
                ? 'bg-slate-900 text-white'
                : 'text-slate-600 hover:bg-slate-50 hover:text-slate-900'
            }`}
          >
            IEEE Paper Filled Results (Tables IV–VII &amp; PDF)
          </button>
          <button
            type="button"
            onClick={() => setEvalView('section5')}
            className={`rounded px-3 py-1.5 text-xs font-medium whitespace-nowrap transition-colors ${
              evalView === 'section5'
                ? 'bg-slate-900 text-white'
                : 'text-slate-600 hover:bg-slate-50 hover:text-slate-900'
            }`}
          >
            Interactive Section 5 Ablation Suite
          </button>
        </div>
        <span className="font-mono text-xs text-slate-500">
          {evalView === 'ieee'
            ? 'NEU-DET 6-Class Protocol · Seed 42'
            : 'Multi-Domain SOP Ablation · Interactive IoU / T'}
        </span>
      </div>

      {evalView === 'ieee' ? (
        <IeeeFilledPanel />
      ) : (
        <>
          {/* Ablation & Threshold Control Bar (Paper Section 5.5) */}
          <div className="flex flex-col gap-4 rounded-lg border border-slate-200 bg-white p-5 lg:flex-row lg:items-end lg:justify-between">
        <div className="flex flex-wrap items-end gap-6">
          <div>
            <label htmlFor="iou-slider" className="block text-xs font-medium text-slate-700">
              Localization IoU:{' '}
              <span className="font-mono font-semibold tabular-nums text-slate-900">
                {iouThreshold.toFixed(2)}
              </span>
            </label>
            <input
              id="iou-slider"
              type="range"
              min={0.3}
              max={0.85}
              step={0.05}
              value={iouThreshold}
              onChange={(e) => setIouThreshold(Number(e.target.value))}
              className="mt-2 h-1.5 w-44 cursor-pointer accent-blue-700"
            />
          </div>
          <div>
            <label htmlFor="eval-conf-slider" className="block text-xs font-medium text-slate-700">
              Confidence Threshold T:{' '}
              <span className="font-mono font-semibold tabular-nums text-slate-900">
                {confidenceThreshold.toFixed(2)}
              </span>
            </label>
            <input
              id="eval-conf-slider"
              type="range"
              min={0.1}
              max={0.95}
              step={0.05}
              value={confidenceThreshold}
              onChange={(e) => setConfidenceThreshold(Number(e.target.value))}
              className="mt-2 h-1.5 w-44 cursor-pointer accent-blue-700"
            />
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {summary && (
            <>
              <button
                type="button"
                onClick={() => void handleCopyLatex()}
                className="inline-flex items-center gap-1.5 rounded-md border border-slate-300 bg-white px-3 py-2 text-xs font-medium text-slate-800 whitespace-nowrap hover:bg-slate-50"
              >
                {copiedLatex ? (
                  <Check className="h-3.5 w-3.5 text-emerald-700" aria-hidden="true" />
                ) : (
                  <Copy className="h-3.5 w-3.5" aria-hidden="true" />
                )}
                {copiedLatex ? 'Copied Tables 5.1–5.4' : 'Copy Section 5 LaTeX'}
              </button>
              <button
                type="button"
                onClick={handleExportJson}
                className="inline-flex items-center gap-1.5 rounded-md border border-slate-300 bg-white px-3 py-2 text-xs font-medium text-slate-800 whitespace-nowrap hover:bg-slate-50"
              >
                <Download className="h-3.5 w-3.5" aria-hidden="true" />
                Export JSON
              </button>
            </>
          )}
          <button
            type="button"
            disabled={loading}
            onClick={() => void runBenchmark(iouThreshold, confidenceThreshold)}
            className="inline-flex items-center gap-1.5 rounded-md bg-blue-700 px-4 py-2 text-xs font-medium text-white whitespace-nowrap hover:bg-blue-800 disabled:opacity-60"
          >
            <Play className="h-3.5 w-3.5" aria-hidden="true" />
            {loading ? 'Running Benchmark…' : 'Run Section 5 Suite'}
          </button>
        </div>
      </div>

      {error && (
        <div role="alert" className="rounded-md border border-red-200 bg-red-50 px-4 py-3 text-xs text-red-800">
          {error}
        </div>
      )}

      {summary && (
        <>
          {/* Headline Paper Metrics Strip */}
          <div className="grid grid-cols-2 divide-x divide-y divide-slate-200 overflow-hidden rounded-lg border border-slate-200 bg-white sm:grid-cols-3 lg:grid-cols-6 lg:divide-y-0">
            {[
              { label: `mAP@${summary.iou_threshold.toFixed(2)}`, value: (summary.map_50 * 100).toFixed(1), unit: '%' },
              { label: 'mAP@0.5:0.95', value: (summary.map_50_95 * 100).toFixed(1), unit: '%' },
              { label: 'Factual Consist.', value: summary.factual_consistency_pct.toFixed(1), unit: '%' },
              { label: 'Severity Acc.', value: summary.severity_accuracy_pct.toFixed(1), unit: '%' },
              { label: "Cohen's κ", value: summary.cohens_kappa.toFixed(3), unit: '' },
              { label: 'Throughput', value: summary.fps.toFixed(1), unit: 'FPS' },
            ].map((kpi) => (
              <div key={kpi.label} className="px-4 py-4">
                <div className="text-xs text-slate-500">{kpi.label}</div>
                <div className="mt-1 font-mono text-2xl font-semibold tabular-nums text-slate-900">
                  {kpi.value}
                  {kpi.unit && <span className="ml-1 text-xs font-normal text-slate-400">{kpi.unit}</span>}
                </div>
              </div>
            ))}
          </div>

          {/* Paper Tables 5.1 & 5.3 */}
          <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
            {/* Table 5.1 — Detection Performance */}
            <div className="rounded-lg border border-slate-200 bg-white p-5 xl:col-span-7">
              <div className="flex items-baseline justify-between gap-2">
                <h2 className="text-sm font-semibold text-slate-900">Table 5.1 · Detection Performance</h2>
                <span className="font-mono text-xs tabular-nums text-slate-500">
                  T={summary.confidence_threshold.toFixed(2)} · IoU={summary.iou_threshold.toFixed(2)}
                </span>
              </div>
              <div className="mt-3 overflow-x-auto">
                <table className="w-full border-collapse text-left text-xs">
                  <thead>
                    <tr className="border-b border-slate-200 bg-slate-50 text-slate-600">
                      <th className="px-3 py-2 font-medium">Method</th>
                      <th className="px-2.5 py-2 text-right font-medium">Precision</th>
                      <th className="px-2.5 py-2 text-right font-medium">Recall</th>
                      <th className="px-2.5 py-2 text-right font-medium">F1</th>
                      <th className="px-2.5 py-2 text-right font-medium">mAP@0.5</th>
                      <th className="px-2.5 py-2 text-right font-medium">mAP@0.5:0.95</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-200">
                    {summary.table_5_1_detection.map((row) => (
                      <tr key={row.method} className="hover:bg-slate-50">
                        <td className="px-3 py-2.5 font-medium text-slate-900">{row.method}</td>
                        <td className="px-2.5 py-2.5 text-right font-mono tabular-nums text-slate-800">
                          {(row.precision * 100).toFixed(1)}%
                        </td>
                        <td className="px-2.5 py-2.5 text-right font-mono tabular-nums text-slate-800">
                          {(row.recall * 100).toFixed(1)}%
                        </td>
                        <td className="px-2.5 py-2.5 text-right font-mono tabular-nums text-slate-800">
                          {(row.f1 * 100).toFixed(1)}%
                        </td>
                        <td className="px-2.5 py-2.5 text-right font-mono tabular-nums font-medium text-blue-700">
                          {(row.map_50 * 100).toFixed(1)}%
                        </td>
                        <td className="px-2.5 py-2.5 text-right font-mono tabular-nums font-medium text-slate-900">
                          {(row.map_50_95 * 100).toFixed(1)}%
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            {/* Table 5.3 — Severity & Action Agreement */}
            <div className="rounded-lg border border-slate-200 bg-white p-5 xl:col-span-5">
              <div className="flex items-baseline justify-between gap-2">
                <h2 className="text-sm font-semibold text-slate-900">
                  Table 5.3 · Severity &amp; Action Agreement
                </h2>
                <span className="text-xs text-slate-500">Rule Base R Ablation</span>
              </div>
              <div className="mt-3 overflow-x-auto">
                <table className="w-full border-collapse text-left text-xs">
                  <thead>
                    <tr className="border-b border-slate-200 bg-slate-50 text-slate-600">
                      <th className="px-3 py-2 font-medium">Method</th>
                      <th className="px-2.5 py-2 text-right font-medium">Severity Acc.</th>
                      <th className="px-2.5 py-2 text-right font-medium">Cohen&rsquo;s κ</th>
                      <th className="px-2.5 py-2 text-right font-medium">Action Acc.</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-200">
                    {summary.table_5_3_agreement.map((row) => (
                      <tr key={row.method} className="hover:bg-slate-50">
                        <td className="px-3 py-2.5 font-medium text-slate-900">{row.method}</td>
                        <td className="px-2.5 py-2.5 text-right font-mono tabular-nums text-slate-800">
                          {row.severity_accuracy_pct.toFixed(1)}%
                        </td>
                        <td className="px-2.5 py-2.5 text-right font-mono tabular-nums font-semibold text-blue-700">
                          {row.cohens_kappa.toFixed(3)}
                        </td>
                        <td className="px-2.5 py-2.5 text-right font-mono tabular-nums text-slate-800">
                          {row.action_accuracy_pct.toFixed(1)}%
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>

          {/* Paper Tables 5.2 & 5.4 */}
          <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
            {/* Table 5.2 — Explanation Quality & Factual Consistency */}
            <div className="rounded-lg border border-slate-200 bg-white p-5 xl:col-span-7">
              <div className="flex items-baseline justify-between gap-2">
                <h2 className="text-sm font-semibold text-slate-900">
                  Table 5.2 · Explanation Quality &amp; Factual Consistency
                </h2>
                <span className="text-xs text-slate-500">Rubric (1–5) + Automated NLP</span>
              </div>
              <div className="mt-3 overflow-x-auto">
                <table className="w-full border-collapse text-left text-xs">
                  <thead>
                    <tr className="border-b border-slate-200 bg-slate-50 text-slate-600">
                      <th className="px-2.5 py-2 font-medium">Method</th>
                      <th className="px-2 py-2 text-right font-medium">Correct.</th>
                      <th className="px-2 py-2 text-right font-medium">Complete.</th>
                      <th className="px-2 py-2 text-right font-medium">Useful.</th>
                      <th className="px-2 py-2 text-right font-medium">Factual %</th>
                      <th className="px-2 py-2 text-right font-medium">ROUGE-L</th>
                      <th className="px-2 py-2 text-right font-medium">BLEU-4</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-200">
                    {summary.table_5_2_explanation.map((row) => (
                      <tr key={row.method} className="hover:bg-slate-50">
                        <td className="px-2.5 py-2.5 font-medium text-slate-900">{row.method}</td>
                        <td className="px-2 py-2.5 text-right font-mono tabular-nums text-slate-800">
                          {row.correctness_5.toFixed(2)}
                        </td>
                        <td className="px-2 py-2.5 text-right font-mono tabular-nums text-slate-800">
                          {row.completeness_5.toFixed(2)}
                        </td>
                        <td className="px-2 py-2.5 text-right font-mono tabular-nums text-slate-800">
                          {row.usefulness_5.toFixed(2)}
                        </td>
                        <td className="px-2 py-2.5 text-right font-mono tabular-nums font-semibold text-blue-700">
                          {row.factual_consistency_pct.toFixed(1)}%
                        </td>
                        <td className="px-2 py-2.5 text-right font-mono tabular-nums text-slate-700">
                          {row.rouge_l.toFixed(3)}
                        </td>
                        <td className="px-2 py-2.5 text-right font-mono tabular-nums text-slate-700">
                          {row.bleu_4.toFixed(3)}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              <div className="mt-3 flex items-center justify-between text-xs text-slate-500">
                <span>Mean Semantic Similarity: {summary.avg_semantic_similarity.toFixed(4)}</span>
                <button
                  type="button"
                  onClick={() => setShowLatex((v) => !v)}
                  className="font-medium text-blue-700 hover:text-blue-900"
                >
                  {showLatex ? 'Hide LaTeX Preview' : 'Preview Section 5.1–5.4 LaTeX'}
                </button>
              </div>
              {showLatex && (
                <pre className="mt-3 max-h-52 overflow-auto rounded border border-slate-200 bg-slate-50 p-3 font-mono text-[11px] text-slate-800">
                  {buildLatexTable(summary)}
                </pre>
              )}
            </div>

            {/* Table 5.4 — Five-Stage Inference Time Breakdown */}
            <div className="rounded-lg border border-slate-200 bg-white p-5 xl:col-span-5">
              <div className="flex items-baseline justify-between gap-2">
                <h2 className="text-sm font-semibold text-slate-900">
                  Table 5.4 · Stage-Wise Inference Time
                </h2>
                <span className="font-mono text-xs tabular-nums text-slate-600">
                  {summary.avg_total_ms.toFixed(2)} ms · {summary.fps.toFixed(1)} FPS
                </span>
              </div>

              <div className="mt-4 space-y-3">
                {[
                  { name: '1. Preprocessing', ms: summary.avg_preprocessing_ms, color: 'bg-slate-400' },
                  { name: '2. Detection (YOLOv8)', ms: summary.avg_yolo_ms, color: 'bg-blue-700' },
                  { name: '3. Fusion & Rule Retrieval', ms: summary.avg_fusion_ms, color: 'bg-cyan-600' },
                  { name: '4. VLM Generation', ms: summary.avg_vlm_ms, color: 'bg-slate-800' },
                ].map((stage) => {
                  const pct = Math.max(2, (stage.ms / Math.max(1, summary.avg_total_ms)) * 100);
                  return (
                    <div key={stage.name} className="space-y-1">
                      <div className="flex items-center justify-between text-xs">
                        <span className="text-slate-700">{stage.name}</span>
                        <span className="font-mono tabular-nums text-slate-900">
                          {stage.ms.toFixed(2)} ms ({pct.toFixed(1)}%)
                        </span>
                      </div>
                      <div className="h-2.5 w-full overflow-hidden rounded-sm bg-slate-100">
                        <div className={`h-full ${stage.color}`} style={{ width: `${pct}%` }} />
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          </div>

          {/* Per-Class Metrics & Confusion Matrix */}
          <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
            <div className="rounded-lg border border-slate-200 bg-white p-5 xl:col-span-6">
              <h2 className="text-sm font-semibold text-slate-900">
                Per-Class Precision, Recall, F1, AP@0.5 &amp; AP@0.5:0.95
              </h2>
              <div className="mt-4 overflow-x-auto">
                <table className="w-full border-collapse text-left text-xs">
                  <thead>
                    <tr className="border-b border-slate-200 bg-slate-50 text-slate-600">
                      <th className="px-2 py-2 font-medium">Class</th>
                      <th className="px-2 py-2 text-right font-medium">Sup.</th>
                      <th className="px-2 py-2 text-right font-medium">Prec.</th>
                      <th className="px-2 py-2 text-right font-medium">Rec.</th>
                      <th className="px-2 py-2 text-right font-medium">AP@0.5</th>
                      <th className="px-2 py-2 text-right font-medium">AP@.5:.95</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-200">
                    {summary.per_class_metrics.map((m) => (
                      <tr key={m.defect_class} className="hover:bg-slate-50">
                        <td className="px-2 py-2 font-mono font-medium text-slate-900">{m.defect_class}</td>
                        <td className="px-2 py-2 text-right font-mono tabular-nums text-slate-600">{m.support}</td>
                        <td className="px-2 py-2 text-right font-mono tabular-nums text-slate-800">
                          {(m.precision * 100).toFixed(1)}%
                        </td>
                        <td className="px-2 py-2 text-right font-mono tabular-nums text-slate-800">
                          {(m.recall * 100).toFixed(1)}%
                        </td>
                        <td className="px-2 py-2 text-right font-mono tabular-nums font-medium text-blue-700">
                          {(m.ap_50 * 100).toFixed(1)}%
                        </td>
                        <td className="px-2 py-2 text-right font-mono tabular-nums text-slate-900">
                          {(m.ap_50_95 * 100).toFixed(1)}%
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            <div className="rounded-lg border border-slate-200 bg-white p-5 xl:col-span-6">
              <div className="flex items-baseline justify-between gap-2">
                <h2 className="text-sm font-semibold text-slate-900">Confusion Matrix</h2>
                <span className="text-xs text-slate-500">Rows: GT · Cols: Pred</span>
              </div>
              <div className="mt-4 overflow-x-auto">
                <table className="w-full table-fixed border-separate border-spacing-0.5 text-center font-mono text-[10px] tabular-nums">
                  <thead>
                    <tr>
                      <th className="w-20 p-1 text-left font-sans text-[10px] font-medium text-slate-500">
                        GT \ Pred
                      </th>
                      {summary.classes.map((cls) => {
                        const shortLabel =
                          cls === 'missing_component'
                            ? 'miss'
                            : cls === 'solder_bridge'
                              ? 'solder'
                              : cls === 'pitting'
                                ? 'pit'
                                : cls.slice(0, 5);
                        return (
                          <th key={cls} title={cls} className="truncate p-1 font-medium text-slate-600">
                            {shortLabel}
                          </th>
                        );
                      })}
                    </tr>
                  </thead>
                  <tbody>
                    {summary.confusion_matrix.map((row, rIdx) => (
                      <tr key={summary.classes[rIdx]}>
                        <th
                          title={summary.classes[rIdx]}
                          className="truncate pr-1.5 text-left font-medium text-slate-700"
                        >
                          {summary.classes[rIdx]}
                        </th>
                        {row.map((val, cIdx) => {
                          const intensity = val / maxCmVal;
                          const isDiag = rIdx === cIdx;
                          const bg =
                            val === 0
                              ? 'bg-slate-50 text-slate-400'
                              : isDiag
                                ? intensity > 0.6
                                  ? 'bg-blue-700 text-white font-semibold'
                                  : 'bg-blue-200 text-blue-950 font-semibold'
                                : 'bg-red-200 text-red-900 font-semibold';
                          return (
                            <td key={`${rIdx}-${cIdx}`} className={`rounded-xs px-1 py-1.5 ${bg}`}>
                              {val}
                            </td>
                          );
                        })}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>

          {/* Specimen-Level Log */}
          <div className="rounded-lg border border-slate-200 bg-white">
            <div className="border-b border-slate-200 px-5 py-3 text-sm font-semibold text-slate-900">
              Specimen-Level Benchmark Breakdown
            </div>
            <div className="overflow-x-auto">
              <table className="w-full border-collapse text-left text-xs">
                <thead>
                  <tr className="border-b border-slate-200 bg-slate-50 text-slate-600">
                    <th className="px-3.5 py-2.5 font-medium">Specimen</th>
                    <th className="px-3.5 py-2.5 font-medium">GT / Pred</th>
                    <th className="px-3 py-2.5 font-medium">Zone</th>
                    <th className="px-3 py-2.5 text-right font-medium">IoU</th>
                    <th className="px-3 py-2.5 font-medium">Severity (P / GT)</th>
                    <th className="px-3 py-2.5 font-medium">Action (P / GT)</th>
                    <th className="px-3 py-2.5 font-medium">Factual</th>
                    <th className="px-3 py-2.5 text-right font-medium">Total ms</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-200">
                  {summary.sample_records.map((rec) => (
                    <tr key={rec.filename} className="hover:bg-slate-50">
                      <td className="px-3.5 py-2 font-mono font-medium text-slate-900">{rec.filename}</td>
                      <td className="px-3.5 py-2 font-mono text-slate-700">
                        {rec.ground_truth_class} / {rec.predicted_class}
                      </td>
                      <td className="px-3 py-2 font-mono text-slate-600">{rec.ground_truth_position}</td>
                      <td className="px-3 py-2 text-right font-mono tabular-nums text-slate-800">
                        {rec.max_iou.toFixed(3)}
                      </td>
                      <td className="px-3 py-2 font-mono text-slate-700">
                        {rec.severity_predicted} / {rec.severity_expected}
                      </td>
                      <td className="px-3 py-2 font-mono text-slate-700">
                        {rec.action_predicted} / {rec.action_expected}
                      </td>
                      <td
                        className={`px-3 py-2 font-medium ${rec.factual_consistent ? 'text-emerald-700' : 'text-red-700'}`}
                      >
                        {rec.factual_consistent ? '✓ Yes' : '✕ No'}
                      </td>
                      <td className="px-3 py-2 text-right font-mono tabular-nums text-slate-600">
                        {rec.total_ms.toFixed(1)} ms
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </>
      )}
        </>
      )}
    </div>
  );
}
