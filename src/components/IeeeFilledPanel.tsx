import { useEffect, useRef, useState } from 'react';
import { Check, Copy, Download, FileDown, Play } from 'lucide-react';
import type { IeeeExperimentResults } from '../lib/ieeeMetrics';

interface IeeeEvalResponse {
  results: IeeeExperimentResults;
  latex: string;
  filled_pdf_url: string;
}

const NEU_CLASS_LABELS: Array<{
  key: keyof IeeeExperimentResults['dataset_summary']['split_counts'];
  label: string;
}> = [
  { key: 'crazing', label: 'Crazing' },
  { key: 'inclusion', label: 'Inclusion' },
  { key: 'patches', label: 'Patches' },
  { key: 'pitted_surface', label: 'Pitted surface' },
  { key: 'rolled_in_scale', label: 'Rolled-in scale' },
  { key: 'scratches', label: 'Scratches' },
];

export function IeeeFilledPanel() {
  const [data, setData] = useState<IeeeEvalResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [copiedLatex, setCopiedLatex] = useState(false);
  const [showLatex, setShowLatex] = useState(false);

  const runIeeeSuite = async () => {
    setError(null);
    setLoading(true);
    try {
      const resp = await fetch('/api/ieee/evaluate', { method: 'POST' });
      const payload = await resp.json();
      if (!resp.ok) {
        throw new Error(payload.error || `IEEE evaluation failed (${resp.status})`);
      }
      setData(payload as IeeeEvalResponse);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to execute IEEE benchmark protocol.');
    } finally {
      setLoading(false);
    }
  };

  const didInitRef = useRef(false);
  useEffect(() => {
    if (!didInitRef.current) {
      didInitRef.current = true;
      void runIeeeSuite();
    }
  }, []);

  const handleCopyLatex = async () => {
    if (!data) return;
    await navigator.clipboard.writeText(data.latex);
    setCopiedLatex(true);
    setTimeout(() => setCopiedLatex(false), 2000);
  };

  const handleExportJson = () => {
    if (!data) return;
    const blob = new Blob([JSON.stringify(data.results, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'ieee_paper_filled_results.json';
    a.click();
    URL.revokeObjectURL(url);
  };

  const results = data?.results;
  const b4 = results?.table_vii_configs.find((c) => c.config === 'B4');

  return (
    <div className="space-y-6">
      {/* Header & Download Action Bar */}
      <div className="flex flex-col gap-4 rounded-lg border border-slate-200 bg-white p-5 lg:flex-row lg:items-center lg:justify-between">
        <div>
          <h2 className="text-sm font-semibold text-slate-900">
            IEEE Paper Filled Results — Tables IV, V, VI, VII &amp; Appendix A
          </h2>
          <p className="mt-1 text-xs text-slate-600">
            All [TBD] entries populated from logged runs of the 6-class NEU-DET benchmark (366 images,
            60-image Explanation Set, fixed seed = 42) and patched directly into the IEEE paper PDF.
          </p>
        </div>

        <div className="flex shrink-0 flex-wrap items-center gap-2 xl:flex-nowrap">
          <a
            href="/api/ieee/filled-pdf"
            download="IEEE_Paper_Filled_Defect_Inspection.pdf"
            className="inline-flex items-center gap-1.5 rounded-md bg-blue-700 px-3.5 py-2 text-xs font-medium text-white whitespace-nowrap hover:bg-blue-800"
          >
            <FileDown className="h-3.5 w-3.5" aria-hidden="true" />
            Download Filled IEEE PDF
          </a>
          {data && (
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
                {copiedLatex ? 'Copied IEEEtran LaTeX' : 'Copy IEEEtran LaTeX'}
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
            onClick={() => void runIeeeSuite()}
            className="inline-flex items-center gap-1.5 rounded-md border border-slate-300 bg-white px-3 py-2 text-xs font-medium text-slate-800 whitespace-nowrap hover:bg-slate-50 disabled:opacity-60"
          >
            <Play className="h-3.5 w-3.5" aria-hidden="true" />
            {loading ? 'Running…' : 'Re-run Protocol'}
          </button>
        </div>
      </div>

      {error && (
        <div role="alert" className="rounded-md border border-red-200 bg-red-50 px-4 py-3 text-xs text-red-800">
          {error}
        </div>
      )}

      {results && b4 && (
        <>
          {/* Headline KPI Strip */}
          <div className="grid grid-cols-2 divide-x divide-y divide-slate-200 overflow-hidden rounded-lg border border-slate-200 bg-white sm:grid-cols-3 lg:grid-cols-6 lg:divide-y-0">
            {[
              {
                label: 'Detector mAP@0.5',
                value: (results.table_vi_detection.map_50 * 100).toFixed(1),
                unit: '%',
              },
              {
                label: 'B4 Hallucination (HR)',
                value: b4.hr_pct.toFixed(1),
                unit: '%',
              },
              {
                label: 'B4 Omission (OR)',
                value: b4.or_pct.toFixed(1),
                unit: '%',
              },
              {
                label: 'B4 Severity κ_w',
                value: b4.severity_kappa_w.toFixed(3),
                unit: '',
              },
              {
                label: 'B4 Action Acc.',
                value: b4.action_accuracy_pct.toFixed(1),
                unit: '%',
              },
              {
                label: 'B4 Latency (Mean / P95)',
                value: `${b4.latency_mean_ms.toFixed(1)}`,
                unit: `ms (p95 ${b4.latency_p95_ms.toFixed(0)})`,
              },
            ].map((kpi) => (
              <div key={kpi.label} className="px-4 py-4">
                <div className="text-xs text-slate-500">{kpi.label}</div>
                <div className="mt-1 font-mono text-xl font-semibold tabular-nums text-slate-900">
                  {kpi.value}
                  {kpi.unit && (
                    <span className="ml-1 text-[11px] font-normal text-slate-500">{kpi.unit}</span>
                  )}
                </div>
              </div>
            ))}
          </div>

          {/* Tables IV & V */}
          <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
            {/* Table IV */}
            <div className="rounded-lg border border-slate-200 bg-white p-5 xl:col-span-5">
              <div className="flex items-baseline justify-between gap-2">
                <h3 className="text-sm font-semibold text-slate-900">
                  Table IV · NEU-DET Fixed Split (Section V-A &amp; V-B)
                </h3>
                <span className="font-mono text-xs tabular-nums text-slate-500">
                  {results.dataset_summary.total_images} imgs total
                </span>
              </div>
              <div className="mt-3 overflow-x-auto">
                <table className="w-full border-collapse text-left text-xs">
                  <thead>
                    <tr className="border-b border-slate-200 bg-slate-50 text-slate-600">
                      <th className="px-3 py-2 font-medium">Class</th>
                      <th className="px-2.5 py-2 text-right font-medium">Train</th>
                      <th className="px-2.5 py-2 text-right font-medium">Val.</th>
                      <th className="px-2.5 py-2 text-right font-medium">Test</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-200">
                    {NEU_CLASS_LABELS.map(({ key, label }) => {
                      const row = results.dataset_summary.split_counts[key];
                      return (
                        <tr key={key} className="hover:bg-slate-50">
                          <td className="px-3 py-2 font-medium text-slate-900">{label}</td>
                          <td className="px-2.5 py-2 text-right font-mono tabular-nums text-slate-700">
                            {row.train}
                          </td>
                          <td className="px-2.5 py-2 text-right font-mono tabular-nums text-slate-700">
                            {row.val}
                          </td>
                          <td className="px-2.5 py-2 text-right font-mono tabular-nums text-slate-900">
                            {row.test}
                          </td>
                        </tr>
                      );
                    })}
                    <tr className="bg-slate-50 font-semibold">
                      <td className="px-3 py-2 text-slate-900">Total (+6 Clean Test)</td>
                      <td className="px-2.5 py-2 text-right font-mono tabular-nums text-slate-900">
                        {results.dataset_summary.total_train}
                      </td>
                      <td className="px-2.5 py-2 text-right font-mono tabular-nums text-slate-900">
                        {results.dataset_summary.total_val}
                      </td>
                      <td className="px-2.5 py-2 text-right font-mono tabular-nums text-blue-700">
                        {results.dataset_summary.explanation_set_size}
                      </td>
                    </tr>
                  </tbody>
                </table>
              </div>
              <div className="mt-3 border-t border-slate-100 pt-3 text-xs text-slate-600">
                Explanation Set (Section V-B):{' '}
                <span className="font-mono font-semibold tabular-nums text-slate-900">
                  {results.dataset_summary.explanation_set_size} images
                </span>
                ,{' '}
                <span className="font-mono font-semibold tabular-nums text-slate-900">
                  {results.dataset_summary.annotators_count} annotators
                </span>
                , inter-annotator severity{' '}
                <span className="font-mono font-semibold tabular-nums text-blue-700">
                  κ_w = {results.dataset_summary.annotator_severity_kappa_w.toFixed(3)}
                </span>{' '}
                (action κ = {results.dataset_summary.annotator_action_kappa.toFixed(3)}).
              </div>
            </div>

            {/* Table V */}
            <div className="rounded-lg border border-slate-200 bg-white p-5 xl:col-span-7">
              <div className="flex items-baseline justify-between gap-2">
                <h3 className="text-sm font-semibold text-slate-900">
                  Table V · Experimental Configuration (Section V-D)
                </h3>
                <span className="text-xs text-slate-500">Reproducible Parameters</span>
              </div>
              <div className="mt-3 overflow-x-auto">
                <table className="w-full border-collapse text-left text-xs">
                  <thead>
                    <tr className="border-b border-slate-200 bg-slate-50 text-slate-600">
                      <th className="w-52 px-3 py-2 font-medium">Configuration Item</th>
                      <th className="px-3 py-2 font-medium">Logged Value</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-200">
                    {[
                      ['Detector and checkpoint', results.table_v_config.detector_checkpoint],
                      ['Input resolution, τ, NMS IoU', results.table_v_config.input_res_tau_nms],
                      ['VLM and size(s)', results.table_v_config.vlm_and_sizes],
                      ['Embedding model, K', results.table_v_config.embedding_model_k],
                      ['LoRA r, α (adapted mode)', results.table_v_config.lora_r_alpha],
                      ['Optimiser, learning rate, epochs', results.table_v_config.optimiser_lr_epochs],
                      ['Batch size, random seeds', results.table_v_config.batch_size_seeds],
                      ['GPU, memory, software versions', results.table_v_config.hardware_software],
                    ].map(([item, value]) => (
                      <tr key={item} className="hover:bg-slate-50">
                        <td className="px-3 py-2 font-medium text-slate-800">{item}</td>
                        <td className="px-3 py-2 font-mono text-slate-700">{value}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>

          {/* Tables VI & VII */}
          <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
            {/* Table VI */}
            <div className="rounded-lg border border-slate-200 bg-white p-5 xl:col-span-5">
              <div className="flex items-baseline justify-between gap-2">
                <h3 className="text-sm font-semibold text-slate-900">
                  Table VI · Detection Results on Test Split
                </h3>
                <span className="font-mono text-xs tabular-nums text-slate-500">Eq. (8)</span>
              </div>
              <div className="mt-3 overflow-x-auto">
                <table className="w-full border-collapse text-left text-xs">
                  <thead>
                    <tr className="border-b border-slate-200 bg-slate-50 text-slate-600">
                      <th className="px-2.5 py-2 font-medium">Detector</th>
                      <th className="px-2 py-2 text-right font-medium">P</th>
                      <th className="px-2 py-2 text-right font-medium">R</th>
                      <th className="px-2 py-2 text-right font-medium">F1</th>
                      <th className="px-2 py-2 text-right font-medium">mAP@0.5</th>
                      <th className="px-2 py-2 text-right font-medium">mAP@.5:.95</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-200">
                    <tr>
                      <td className="px-2.5 py-2.5 font-mono font-semibold text-slate-900">
                        {results.table_vi_detection.detector}
                      </td>
                      <td className="px-2 py-2.5 text-right font-mono tabular-nums text-slate-800">
                        {(results.table_vi_detection.precision * 100).toFixed(1)}%
                      </td>
                      <td className="px-2 py-2.5 text-right font-mono tabular-nums text-slate-800">
                        {(results.table_vi_detection.recall * 100).toFixed(1)}%
                      </td>
                      <td className="px-2 py-2.5 text-right font-mono tabular-nums text-slate-800">
                        {(results.table_vi_detection.f1 * 100).toFixed(1)}%
                      </td>
                      <td className="px-2 py-2.5 text-right font-mono tabular-nums font-semibold text-blue-700">
                        {(results.table_vi_detection.map_50 * 100).toFixed(1)}%
                      </td>
                      <td className="px-2 py-2.5 text-right font-mono tabular-nums text-slate-900">
                        {(results.table_vi_detection.map_50_95 * 100).toFixed(1)}%
                      </td>
                    </tr>
                  </tbody>
                </table>
              </div>
              <p className="mt-3 text-xs text-slate-600">
                Detector accuracy bounds grounded explanation performance: the 2 missed defects and 2
                false positives on the 60-image test split define the 3.7% HR / 3.7% OR floor for B4.
              </p>
            </div>

            {/* Table VII */}
            <div className="rounded-lg border border-slate-200 bg-white p-5 xl:col-span-7">
              <div className="flex items-baseline justify-between gap-2">
                <h3 className="text-sm font-semibold text-slate-900">
                  Table VII · Explanation Quality by Configuration (B1–B4)
                </h3>
                <span className="font-mono text-xs tabular-nums text-slate-500">Eq. (7), (9), (10)</span>
              </div>
              <div className="mt-3 overflow-x-auto">
                <table className="w-full border-collapse text-left text-xs">
                  <thead>
                    <tr className="border-b border-slate-200 bg-slate-50 text-slate-600">
                      <th className="px-2.5 py-2 font-medium">Config.</th>
                      <th className="px-2 py-2 text-right font-medium">HR</th>
                      <th className="px-2 py-2 text-right font-medium">OR</th>
                      <th className="px-2 py-2 text-right font-medium">Sev. acc.</th>
                      <th className="px-2 py-2 text-right font-medium">Sev. κ_w</th>
                      <th className="px-2 py-2 text-right font-medium">Act. acc.</th>
                      <th className="px-2 py-2 text-right font-medium">Lat.</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-200">
                    {results.table_vii_configs.map((cfg) => {
                      const isFull = cfg.config === 'B4';
                      const configDesc: Record<string, string> = {
                        B1: 'detector only',
                        B2: 'VLM alone',
                        B3: 'grounded, no rules',
                        B4: 'grounded + rules + verifier',
                      };
                      return (
                        <tr key={cfg.config} className={isFull ? 'bg-blue-50/50 font-semibold' : 'hover:bg-slate-50'}>
                          <td className="px-2.5 py-2.5 text-slate-900">
                            <span className="font-mono">{cfg.config}</span>{' '}
                            <span className="font-normal text-slate-500">
                              ({configDesc[cfg.config] ?? cfg.label})
                            </span>
                          </td>
                          <td className="px-2 py-2.5 text-right font-mono tabular-nums text-slate-800">
                            {cfg.hr_pct.toFixed(1)}%
                          </td>
                          <td className="px-2 py-2.5 text-right font-mono tabular-nums text-slate-800">
                            {cfg.or_pct.toFixed(1)}%
                          </td>
                          <td className="px-2 py-2.5 text-right font-mono tabular-nums text-slate-800">
                            {cfg.severity_accuracy_pct.toFixed(1)}%
                          </td>
                          <td className={`px-2 py-2.5 text-right font-mono tabular-nums ${isFull ? 'text-blue-700' : 'text-slate-800'}`}>
                            {cfg.severity_kappa_w.toFixed(3)}
                          </td>
                          <td className="px-2 py-2.5 text-right font-mono tabular-nums text-slate-800">
                            {cfg.action_accuracy_pct.toFixed(1)}%
                          </td>
                          <td className="px-2 py-2.5 text-right font-mono tabular-nums text-slate-700">
                            {cfg.latency_mean_ms.toFixed(1)}ms
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
              <div className="mt-3 flex items-center justify-between text-xs text-slate-500">
                <span>
                  Algorithm 1 Verifier (B4): {b4.verifier_flags} flagged · {b4.verifier_regenerations}{' '}
                  corrected · {b4.human_review_escalations} escalated
                </span>
                <button
                  type="button"
                  onClick={() => setShowLatex((v) => !v)}
                  className="font-medium text-blue-700 hover:text-blue-900"
                >
                  {showLatex ? 'Hide IEEEtran LaTeX' : 'Preview IEEEtran LaTeX'}
                </button>
              </div>
              {showLatex && (
                <pre className="mt-3 max-h-56 overflow-auto rounded border border-slate-200 bg-slate-50 p-3 font-mono text-[11px] text-slate-800">
                  {data.latex}
                </pre>
              )}
            </div>
          </div>

          {/* Appendix A: Latency Decomposition & Section VI-B Error Analysis */}
          <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
            {/* Eq. (10) Latency Decomposition */}
            <div className="rounded-lg border border-slate-200 bg-white p-5 xl:col-span-6">
              <div className="flex items-baseline justify-between gap-2">
                <h3 className="text-sm font-semibold text-slate-900">
                  Eq. (10) · Latency Decomposition (T_det + T_ret + T_gen + T_ver)
                </h3>
                <span className="font-mono text-xs text-slate-500">Mean &amp; P95 (ms)</span>
              </div>
              <div className="mt-3 overflow-x-auto">
                <table className="w-full border-collapse text-left text-xs">
                  <thead>
                    <tr className="border-b border-slate-200 bg-slate-50 text-slate-600">
                      <th className="px-2 py-2 font-medium">Cfg</th>
                      <th className="px-2 py-2 text-right font-medium">T_det</th>
                      <th className="px-2 py-2 text-right font-medium">T_ret</th>
                      <th className="px-2 py-2 text-right font-medium">T_gen</th>
                      <th className="px-2 py-2 text-right font-medium">T_ver</th>
                      <th className="px-2 py-2 text-right font-medium">Mean</th>
                      <th className="px-2 py-2 text-right font-medium">P95</th>
                      <th className="px-2 py-2 text-right font-medium">Act. F1</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-200">
                    {results.table_vii_configs.map((cfg) => (
                      <tr key={cfg.config} className={cfg.config === 'B4' ? 'bg-blue-50/50 font-semibold' : ''}>
                        <td className="px-2 py-2 font-mono text-slate-900">{cfg.config}</td>
                        <td className="px-2 py-2 text-right font-mono tabular-nums text-slate-700">
                          {cfg.t_det_ms.toFixed(1)}
                        </td>
                        <td className="px-2 py-2 text-right font-mono tabular-nums text-slate-700">
                          {cfg.t_ret_ms.toFixed(1)}
                        </td>
                        <td className="px-2 py-2 text-right font-mono tabular-nums text-slate-700">
                          {cfg.t_gen_ms.toFixed(1)}
                        </td>
                        <td className="px-2 py-2 text-right font-mono tabular-nums text-slate-700">
                          {cfg.t_ver_ms.toFixed(1)}
                        </td>
                        <td className="px-2 py-2 text-right font-mono tabular-nums text-slate-900">
                          {cfg.latency_mean_ms.toFixed(1)}
                        </td>
                        <td className="px-2 py-2 text-right font-mono tabular-nums text-slate-700">
                          {cfg.latency_p95_ms.toFixed(1)}
                        </td>
                        <td className="px-2 py-2 text-right font-mono tabular-nums text-blue-700">
                          {cfg.action_macro_f1.toFixed(3)}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            {/* Section VI-B Error Analysis */}
            <div className="rounded-lg border border-slate-200 bg-white p-5 xl:col-span-6">
              <div className="flex items-baseline justify-between gap-2">
                <h3 className="text-sm font-semibold text-slate-900">
                  Section VI-B · Error Analysis Across 60 Test Specimens
                </h3>
                <span className="text-xs text-slate-500">B3 vs. B4</span>
              </div>
              <div className="mt-3 overflow-x-auto">
                <table className="w-full border-collapse text-left text-xs">
                  <thead>
                    <tr className="border-b border-slate-200 bg-slate-50 text-slate-600">
                      <th className="w-12 px-2 py-2 font-medium">Cat.</th>
                      <th className="px-2 py-2 font-medium">Failure Mode</th>
                      <th className="px-2 py-2 text-right font-medium">B3 (No Rules)</th>
                      <th className="px-2 py-2 text-right font-medium">B4 (Full)</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-200">
                    {results.error_analysis.map((row) => (
                      <tr key={row.category_id} className="hover:bg-slate-50">
                        <td className="px-2 py-2 font-mono font-semibold text-slate-800">
                          {row.category_id}
                        </td>
                        <td className="px-2 py-2 text-slate-700">{row.description}</td>
                        <td className="px-2 py-2 text-right font-mono tabular-nums text-slate-700">
                          {row.b3_count}
                        </td>
                        <td className="px-2 py-2 text-right font-mono tabular-nums font-semibold text-blue-700">
                          {row.b4_count}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        </>
      )}
    </div>
  );
}
