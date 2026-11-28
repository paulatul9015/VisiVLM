import { useEffect, useRef, useState } from 'react';
import { Camera, ChevronDown, ChevronRight, Play, Upload, X } from 'lucide-react';
import type {
  InspectionResult,
  ProductCategory,
  RecommendedAction,
  SampleSpecimen,
  SeverityLevel,
  VlmMode,
} from '../types/inspection';
import { AnnotatedViewport } from './AnnotatedViewport';

interface LiveInspectionTabProps {
  samples: SampleSpecimen[];
  geminiConfigured: boolean;
  onInspectionComplete?: (result: InspectionResult) => void;
}

const CATEGORY_LABELS: Record<ProductCategory, string> = {
  metal_surface: 'Metal Surface & Castings (NEU-DET / ASTM A480)',
  pcb_assembly: 'PCB & Electronic Assembly (IPC-A-610)',
  textile_bottle: 'VisA / Textile & Glass Containers (MVTec AD)',
};

export function severityGlyph(severity: SeverityLevel): { symbol: string; colorClass: string; label: string } {
  switch (severity) {
    case 'none':
      return { symbol: '○', colorClass: 'text-emerald-700', label: 'None' };
    case 'minor':
      return { symbol: '●', colorClass: 'text-amber-700', label: 'Minor' };
    case 'major':
      return { symbol: '▲', colorClass: 'text-orange-700', label: 'Major' };
    case 'critical':
      return { symbol: '✖', colorClass: 'text-red-700', label: 'Critical' };
  }
}

export function actionGlyph(action: RecommendedAction): { symbol: string; colorClass: string; label: string } {
  switch (action) {
    case 'pass':
      return { symbol: '✓', colorClass: 'text-emerald-700', label: 'Pass' };
    case 'rework':
      return { symbol: '↻', colorClass: 'text-amber-700', label: 'Rework' };
    case 'escalate':
      return { symbol: '◆', colorClass: 'text-orange-700', label: 'Escalate' };
    case 'reject':
      return { symbol: '✕', colorClass: 'text-red-700', label: 'Reject' };
  }
}

export function LiveInspectionTab({
  samples,
  geminiConfigured,
  onInspectionComplete,
}: LiveInspectionTabProps) {
  const [inputMode, setInputMode] = useState<'sample' | 'upload' | 'webcam'>('sample');
  const [selectedSample, setSelectedSample] = useState<string>(samples[0]?.filename ?? '');
  const [productCategory, setProductCategory] = useState<ProductCategory>(
    samples[0]?.category ?? 'metal_surface',
  );
  const [operatorQuery, setOperatorQuery] = useState<string>(
    samples[0]?.sample_query ?? 'Is this scratch acceptable for an automotive outer casing?',
  );
  const [vlmMode, setVlmMode] = useState<VlmMode>('demo');
  const [confidenceThreshold, setConfidenceThreshold] = useState<number>(0.25);
  const [useRuleBase, setUseRuleBase] = useState<boolean>(true);

  const [uploadedPreviewUrl, setUploadedPreviewUrl] = useState<string | null>(null);
  const [uploadedBase64, setUploadedBase64] = useState<string | null>(null);
  const [uploadedFilename, setUploadedFilename] = useState<string>('uploaded_part.png');
  const [uploadedMime, setUploadedMime] = useState<string>('image/png');

  const [webcamActive, setWebcamActive] = useState(false);
  const [webcamError, setWebcamError] = useState<string | null>(null);
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);

  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<InspectionResult | null>(null);
  const [showMesJson, setShowMesJson] = useState(false);
  const [showFusionPrompt, setShowFusionPrompt] = useState(false);

  useEffect(() => {
    if (!selectedSample && samples.length > 0) {
      const first = samples[0];
      setSelectedSample(first.filename);
      setProductCategory(first.category);
      setOperatorQuery(first.sample_query);
    }
  }, [samples, selectedSample]);

  const autoRanRef = useRef(false);
  useEffect(() => {
    if (!autoRanRef.current && samples.length > 0 && selectedSample) {
      autoRanRef.current = true;
      void handleRunInspection(selectedSample, samples[0].category, samples[0].sample_query, 'demo', 0.25, true);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [samples, selectedSample]);

  useEffect(() => {
    return () => {
      streamRef.current?.getTracks().forEach((t) => t.stop());
    };
  }, []);

  const handleSampleChange = (filename: string) => {
    setSelectedSample(filename);
    const match = samples.find((s) => s.filename === filename);
    if (match) {
      setProductCategory(match.category);
      setOperatorQuery(match.sample_query);
    }
  };

  const handleFileUpload = (file: File | null) => {
    if (!file) return;
    setError(null);
    setUploadedFilename(file.name);
    setUploadedMime(file.type || 'image/png');
    const reader = new FileReader();
    reader.onload = () => {
      const dataUrl = String(reader.result ?? '');
      setUploadedPreviewUrl(dataUrl);
      setUploadedBase64(dataUrl);
    };
    reader.readAsDataURL(file);
  };

  const startWebcam = async () => {
    setWebcamError(null);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'environment' } });
      streamRef.current = stream;
      setWebcamActive(true);
      requestAnimationFrame(() => {
        if (videoRef.current) {
          videoRef.current.srcObject = stream;
        }
      });
    } catch (err) {
      setWebcamError(
        err instanceof Error
          ? `Camera unavailable: ${err.message}. Use Upload or Sample Specimen instead.`
          : 'Camera unavailable in this browser environment.',
      );
    }
  };

  const stopWebcam = () => {
    streamRef.current?.getTracks().forEach((t) => t.stop());
    streamRef.current = null;
    setWebcamActive(false);
  };

  const captureWebcamFrame = () => {
    const video = videoRef.current;
    if (!video) return;
    const canvas = document.createElement('canvas');
    canvas.width = video.videoWidth || 640;
    canvas.height = video.videoHeight || 480;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    const dataUrl = canvas.toDataURL('image/png');
    setUploadedPreviewUrl(dataUrl);
    setUploadedBase64(dataUrl);
    setUploadedFilename('optical_camera_frame.png');
    setUploadedMime('image/png');
    stopWebcam();
  };

  const handleRunInspection = async (
    overrideSample?: string,
    overrideCat?: ProductCategory,
    overrideQuery?: string,
    overrideMode?: VlmMode,
    overrideConf?: number,
    overrideRuleBase?: boolean,
  ) => {
    setError(null);
    const activeMode = overrideMode ?? vlmMode;
    const activeCat = overrideCat ?? productCategory;
    const activeQuery = overrideQuery ?? operatorQuery;
    const activeConf = overrideConf ?? confidenceThreshold;
    const activeRuleBase = overrideRuleBase ?? useRuleBase;

    if (inputMode !== 'sample' && !overrideSample && !uploadedBase64) {
      setError('Please upload an industrial part image or capture a camera frame before running inspection.');
      return;
    }

    setLoading(true);
    try {
      const body =
        inputMode === 'sample' || overrideSample
          ? {
              sampleFilename: overrideSample ?? selectedSample,
              productCategory: activeCat,
              operatorQuery: activeQuery,
              vlmMode: activeMode,
              confidenceThreshold: activeConf,
              useRuleBase: activeRuleBase,
            }
          : {
              imageBase64: uploadedBase64,
              mimeType: uploadedMime,
              filename: uploadedFilename,
              productCategory: activeCat,
              operatorQuery: activeQuery,
              vlmMode: activeMode,
              confidenceThreshold: activeConf,
              useRuleBase: activeRuleBase,
            };

      const resp = await fetch('/api/inspect', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      });
      const data = await resp.json();
      if (!resp.ok) {
        throw new Error(data.error || `Inspection request failed (${resp.status})`);
      }
      setResult(data as InspectionResult);
      onInspectionComplete?.(data as InspectionResult);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unexpected inspection error.');
    } finally {
      setLoading(false);
    }
  };

  const currentPreviewUrl =
    inputMode === 'sample'
      ? selectedSample
        ? `/api/samples/image/${encodeURIComponent(selectedSample)}`
        : null
      : uploadedPreviewUrl;

  const currentFilename = inputMode === 'sample' ? selectedSample : uploadedFilename;

  return (
    <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
      <section className="space-y-5 xl:col-span-4" aria-label="Inspection parameters">
        <div className="rounded-lg border border-slate-200 bg-white p-5">
          <h2 className="text-sm font-semibold text-slate-900">1. Optical Input Source</h2>
          <div className="mt-3 grid grid-cols-3 gap-1 rounded-md bg-slate-100 p-1" role="tablist" aria-label="Input source mode">
            {(
              [
                ['sample', 'Sample'],
                ['upload', 'Upload'],
                ['webcam', 'Camera'],
              ] as const
            ).map(([mode, label]) => (
              <button
                key={mode}
                type="button"
                role="tab"
                aria-selected={inputMode === mode}
                onClick={() => {
                  setInputMode(mode);
                  if (mode !== 'webcam') stopWebcam();
                }}
                className={`rounded px-3 py-1.5 text-xs font-medium whitespace-nowrap transition-colors ${
                  inputMode === mode
                    ? 'bg-white text-slate-900 shadow-xs'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                {label}
              </button>
            ))}
          </div>

          {inputMode === 'sample' && (
            <div className="mt-4 space-y-2">
              <label htmlFor="specimen-select" className="block text-xs font-medium text-slate-700">
                Annotated Test Specimen ({samples.length} available)
              </label>
              <select
                id="specimen-select"
                value={selectedSample}
                onChange={(e) => handleSampleChange(e.target.value)}
                className="w-full rounded-md border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900 focus:border-blue-600 focus:outline-none focus:ring-2 focus:ring-blue-600/20"
              >
                {samples.map((s) => (
                  <option key={s.filename} value={s.filename}>
                    {s.filename} — {s.title}
                  </option>
                ))}
              </select>
            </div>
          )}

          {inputMode === 'upload' && (
            <div className="mt-4 space-y-2">
              <label
                htmlFor="single-image-upload"
                className="flex cursor-pointer flex-col items-center justify-center rounded-md border border-dashed border-slate-300 bg-slate-50 px-4 py-6 text-center transition-colors hover:border-blue-500 hover:bg-blue-50/40"
              >
                <Upload className="h-5 w-5 text-slate-500" aria-hidden="true" />
                <span className="mt-2 text-xs font-medium text-slate-800">
                  {uploadedBase64 ? uploadedFilename : 'Select industrial part image (PNG, JPG)'}
                </span>
                <span className="mt-0.5 text-xs text-slate-500">Click to browse local filesystem</span>
                <input
                  id="single-image-upload"
                  type="file"
                  accept="image/png,image/jpeg,image/webp"
                  className="sr-only"
                  onChange={(e) => handleFileUpload(e.target.files?.[0] ?? null)}
                />
              </label>
            </div>
          )}

          {inputMode === 'webcam' && (
            <div className="mt-4 space-y-3">
              {!webcamActive ? (
                <button
                  type="button"
                  onClick={startWebcam}
                  className="inline-flex w-full items-center justify-center gap-2 rounded-md border border-slate-300 bg-white px-4 py-2.5 text-xs font-medium text-slate-800 transition-colors hover:bg-slate-50"
                >
                  <Camera className="h-4 w-4" aria-hidden="true" />
                  Activate Optical Camera
                </button>
              ) : (
                <div className="space-y-2">
                  <video
                    ref={videoRef}
                    autoPlay
                    playsInline
                    muted
                    className="aspect-[4/3] w-full rounded border border-slate-200 bg-slate-950 object-cover"
                  />
                  <div className="flex gap-2">
                    <button
                      type="button"
                      onClick={captureWebcamFrame}
                      className="flex-1 rounded-md bg-blue-700 px-3 py-2 text-xs font-medium text-white hover:bg-blue-800"
                    >
                      Capture Frame
                    </button>
                    <button
                      type="button"
                      onClick={stopWebcam}
                      aria-label="Stop camera stream"
                      className="rounded-md border border-slate-300 px-3 py-2 text-xs text-slate-700 hover:bg-slate-50"
                    >
                      <X className="h-4 w-4" />
                    </button>
                  </div>
                </div>
              )}
              {webcamError && <p className="text-xs text-red-700">{webcamError}</p>}
            </div>
          )}
        </div>

        <div className="rounded-lg border border-slate-200 bg-white p-5 space-y-4">
          <h2 className="text-sm font-semibold text-slate-900">2. Pipeline &amp; Ablation Controls</h2>

          <div className="space-y-1.5">
            <label htmlFor="category-select" className="block text-xs font-medium text-slate-700">
              Product Category (Rule Base R)
            </label>
            <select
              id="category-select"
              value={productCategory}
              onChange={(e) => setProductCategory(e.target.value as ProductCategory)}
              className="w-full rounded-md border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900 focus:border-blue-600 focus:outline-none focus:ring-2 focus:ring-blue-600/20"
            >
              {(Object.entries(CATEGORY_LABELS) as Array<[ProductCategory, string]>).map(([val, lbl]) => (
                <option key={val} value={val}>
                  {lbl}
                </option>
              ))}
            </select>
          </div>

          <div className="space-y-1.5">
            <span className="block text-xs font-medium text-slate-700">VLM Reasoning Backend</span>
            <div className="grid grid-cols-2 gap-1 rounded-md bg-slate-100 p-1">
              <button
                type="button"
                onClick={() => setVlmMode('demo')}
                className={`rounded px-3 py-1.5 text-xs font-medium whitespace-nowrap transition-colors ${
                  vlmMode === 'demo' ? 'bg-white text-slate-900 shadow-xs' : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                Demo Mode
              </button>
              <button
                type="button"
                onClick={() => setVlmMode('gemini')}
                className={`rounded px-3 py-1.5 text-xs font-medium whitespace-nowrap transition-colors ${
                  vlmMode === 'gemini' ? 'bg-white text-slate-900 shadow-xs' : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                Gemini Vision API
              </button>
            </div>
            <p className="text-xs text-slate-500">
              {vlmMode === 'demo'
                ? 'Deterministic simulator aligned with Section 3.5 MES JSON & Section 3.6 post-check.'
                : geminiConfigured
                  ? 'Live server-side multimodal reasoning via Gemini Vision + post-check.'
                  : 'Uses server GEMINI_API_KEY secret when configured.'}
            </p>
          </div>

          {/* Section 5.5 Ablation Controls: Confidence Threshold T + Rule Base R Toggle */}
          <div className="space-y-3 border-t border-slate-200 pt-3">
            <div>
              <div className="flex items-center justify-between text-xs">
                <label htmlFor="conf-threshold-slider" className="font-medium text-slate-700">
                  Confidence Threshold (T)
                </label>
                <span className="font-mono font-semibold tabular-nums text-slate-900">
                  {confidenceThreshold.toFixed(2)}
                </span>
              </div>
              <input
                id="conf-threshold-slider"
                type="range"
                min={0.1}
                max={0.95}
                step={0.05}
                value={confidenceThreshold}
                onChange={(e) => setConfidenceThreshold(Number(e.target.value))}
                className="mt-1.5 h-1.5 w-full cursor-pointer accent-blue-700"
              />
            </div>

            <label className="flex cursor-pointer items-start gap-2.5 text-xs text-slate-700">
              <input
                type="checkbox"
                checked={useRuleBase}
                onChange={(e) => setUseRuleBase(e.target.checked)}
                className="mt-0.5 h-4 w-4 rounded border-slate-300 text-blue-700 focus:ring-blue-600"
              />
              <span>
                <span className="font-medium text-slate-900">Use Rule Base R &amp; Post-Check</span>
                <span className="block text-[11px] text-slate-500">
                  Uncheck to test &ldquo;Proposed, no rule base&rdquo; ablation (Section 5.5).
                </span>
              </span>
            </label>
          </div>

          <div className="space-y-1.5">
            <label htmlFor="operator-query" className="block text-xs font-medium text-slate-700">
              Operator Inspection Query (Multimodal Prompt Injection)
            </label>
            <textarea
              id="operator-query"
              rows={3}
              value={operatorQuery}
              onChange={(e) => setOperatorQuery(e.target.value)}
              placeholder="e.g., Is this scratch acceptable for an automotive outer casing?"
              className="w-full rounded-md border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900 placeholder:text-slate-400 focus:border-blue-600 focus:outline-none focus:ring-2 focus:ring-blue-600/20"
            />
          </div>

          {error && (
            <div role="alert" className="rounded-md border border-red-200 bg-red-50 px-3 py-2.5 text-xs text-red-800">
              {error}
            </div>
          )}

          <button
            type="button"
            disabled={loading}
            onClick={() => void handleRunInspection()}
            className="inline-flex w-full items-center justify-center gap-2 rounded-md bg-blue-700 px-4 py-2.5 text-sm font-medium text-white whitespace-nowrap transition-colors hover:bg-blue-800 disabled:cursor-not-allowed disabled:opacity-60"
          >
            <Play className="h-4 w-4" aria-hidden="true" />
            {loading ? 'Running 5-Stage Pipeline…' : 'Run 5-Stage Inspection'}
          </button>
        </div>
      </section>

      <section className="space-y-6 xl:col-span-8" aria-label="Inspection results">
        <AnnotatedViewport
          imageUrl={currentPreviewUrl}
          imageWidth={result?.detection.image_width ?? 480}
          imageHeight={result?.detection.image_height ?? 320}
          detections={result?.detection.detections ?? []}
          filename={currentFilename}
        />

        {result && (
          <div className="rounded-lg border border-slate-200 bg-white">
            <div className="grid grid-cols-2 divide-x divide-y divide-slate-200 border-b border-slate-200 sm:grid-cols-4 sm:divide-y-0">
              <div className="px-4 py-3.5">
                <div className="text-xs text-slate-500">Severity</div>
                <div
                  className={`mt-1 font-display text-lg font-semibold ${severityGlyph(result.report.severity).colorClass}`}
                >
                  <span aria-hidden="true" className="mr-1.5">
                    {severityGlyph(result.report.severity).symbol}
                  </span>
                  {severityGlyph(result.report.severity).label}
                </div>
              </div>
              <div className="px-4 py-3.5">
                <div className="text-xs text-slate-500">Recommended Action</div>
                <div
                  className={`mt-1 font-display text-lg font-semibold ${actionGlyph(result.report.recommended_action).colorClass}`}
                >
                  <span aria-hidden="true" className="mr-1.5">
                    {actionGlyph(result.report.recommended_action).symbol}
                  </span>
                  {actionGlyph(result.report.recommended_action).label}
                </div>
              </div>
              <div className="px-4 py-3.5">
                <div className="text-xs text-slate-500">Confidence</div>
                <div className="mt-1 font-mono text-lg font-semibold tabular-nums text-slate-900">
                  {(result.report.confidence * 100).toFixed(1)}
                  <span className="ml-0.5 text-xs font-normal text-slate-500">%</span>
                </div>
              </div>
              <div className="px-4 py-3.5">
                <div className="text-xs text-slate-500">End-to-End Latency</div>
                <div className="mt-1 font-mono text-lg font-semibold tabular-nums text-slate-900">
                  {result.total_latency_ms.toFixed(1)}
                  <span className="ml-1 text-xs font-normal text-slate-500">ms</span>
                </div>
              </div>
            </div>

            <div className="space-y-4 p-5">
              <div className="flex flex-wrap items-center gap-2 text-xs text-slate-500">
                <span className="font-medium text-slate-700">{result.report.sop_compliance_verdict}</span>
                <span aria-hidden="true">·</span>
                <span className="font-mono">{result.report.vlm_backend}</span>
                <span aria-hidden="true">·</span>
                <span className="font-mono tabular-nums">
                  Pre {result.detection.preprocessing_ms}ms / YOLO {result.detection.latency_ms}ms / Fusion{' '}
                  {result.fusion_context.fusion_latency_ms}ms / VLM {result.report.latency_ms}ms
                </span>
              </div>

              {result.report.early_exit_no_defect && (
                <div className="rounded-md border border-emerald-200 bg-emerald-50 px-3.5 py-2.5 text-xs text-emerald-900">
                  <span className="font-semibold">Algorithm Step 3 Early-Exit:</span> Detector output D is empty
                  above threshold T={result.detection.confidence_threshold.toFixed(2)}; unit cleared immediately
                  with 0.0 ms VLM generation overhead.
                </div>
              )}

              {result.report.post_check_applied && result.report.post_check_note && (
                <div className="rounded-md border border-red-200 bg-red-50 px-3.5 py-2.5 text-xs text-red-900">
                  <span className="font-semibold">Stage 5 Deterministic Severity Post-Check:</span>{' '}
                  {result.report.post_check_note}
                </div>
              )}

              <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
                <div className="space-y-1">
                  <h3 className="text-xs font-semibold text-slate-900">Defect Description</h3>
                  <p className="text-sm leading-relaxed text-slate-700">{result.report.description}</p>
                </div>
                <div className="space-y-1">
                  <h3 className="text-xs font-semibold text-slate-900">Engineering Rationale &amp; Mitigation</h3>
                  <p className="text-sm leading-relaxed text-slate-700">{result.report.rationale}</p>
                </div>
              </div>

              <div className="border-t border-slate-200 pt-4">
                <h3 className="text-xs font-semibold text-slate-900">Operator Query Response</h3>
                <p className="mt-1 text-sm leading-relaxed text-slate-800">{result.report.query_answer}</p>
              </div>

              <div className="flex flex-wrap items-center gap-5 border-t border-slate-200 pt-3">
                <button
                  type="button"
                  aria-expanded={showMesJson}
                  onClick={() => setShowMesJson((v) => !v)}
                  className="inline-flex items-center gap-1.5 text-xs font-medium text-blue-700 hover:text-blue-900"
                >
                  {showMesJson ? (
                    <ChevronDown className="h-3.5 w-3.5" aria-hidden="true" />
                  ) : (
                    <ChevronRight className="h-3.5 w-3.5" aria-hidden="true" />
                  )}
                  {showMesJson ? 'Hide MES 4-Field JSON' : 'Inspect MES 4-Field JSON (Section 3.5)'}
                </button>

                <button
                  type="button"
                  aria-expanded={showFusionPrompt}
                  onClick={() => setShowFusionPrompt((v) => !v)}
                  className="inline-flex items-center gap-1.5 text-xs font-medium text-slate-700 hover:text-slate-950"
                >
                  {showFusionPrompt ? (
                    <ChevronDown className="h-3.5 w-3.5" aria-hidden="true" />
                  ) : (
                    <ChevronRight className="h-3.5 w-3.5" aria-hidden="true" />
                  )}
                  {showFusionPrompt ? 'Hide Fusion Prompt' : 'Inspect Stage 3 Fusion Prompt'}
                </button>
              </div>

              {showMesJson && (
                <pre className="max-h-56 overflow-auto rounded-md border border-slate-200 bg-slate-50 p-3 font-mono text-xs leading-relaxed text-slate-800">
                  {JSON.stringify(result.mes_json, null, 2)}
                </pre>
              )}

              {showFusionPrompt && (
                <pre className="max-h-64 overflow-auto rounded-md border border-slate-200 bg-slate-50 p-3 font-mono text-xs leading-relaxed text-slate-800">
                  {result.fusion_context.user_prompt}
                </pre>
              )}
            </div>
          </div>
        )}
      </section>
    </div>
  );
}
