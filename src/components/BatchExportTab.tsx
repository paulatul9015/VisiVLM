import { useState } from 'react';
import { jsPDF } from 'jspdf';
import { Download, FileSpreadsheet, FileText, FolderOpen, Play, Trash2 } from 'lucide-react';
import { generateCsvReport } from '../lib/metrics';
import type { BatchRow, ProductCategory, SampleSpecimen, VlmMode } from '../types/inspection';
import { actionGlyph, severityGlyph } from './LiveInspectionTab';

interface BatchExportTabProps {
  samples: SampleSpecimen[];
}

interface QueuedUpload {
  filename: string;
  imageBase64: string;
  mimeType: string;
}

export function BatchExportTab({ samples }: BatchExportTabProps) {
  const [category, setCategory] = useState<ProductCategory>('metal_surface');
  const [vlmMode, setVlmMode] = useState<VlmMode>('demo');
  const [queuedUploads, setQueuedUploads] = useState<QueuedUpload[]>([]);
  const [rows, setRows] = useState<BatchRow[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [statusMessage, setStatusMessage] = useState<string | null>(null);

  const handleMultiFileUpload = async (fileList: FileList | null) => {
    if (!fileList || fileList.length === 0) return;
    setError(null);
    const items: QueuedUpload[] = [];
    for (const file of Array.from(fileList)) {
      const dataUrl = await new Promise<string>((resolve) => {
        const reader = new FileReader();
        reader.onload = () => resolve(String(reader.result ?? ''));
        reader.readAsDataURL(file);
      });
      items.push({
        filename: file.name,
        imageBase64: dataUrl,
        mimeType: file.type || 'image/png',
      });
    }
    setQueuedUploads((prev) => [...prev, ...items]);
  };

  const runBatch = async (useAllSamples: boolean) => {
    setError(null);
    setStatusMessage(null);
    if (!useAllSamples && queuedUploads.length === 0) {
      setError('Upload one or more images first, or click "Run Sample Batch" to inspect all 10 specimens.');
      return;
    }

    setLoading(true);
    try {
      const resp = await fetch('/api/inspect/batch', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(
          useAllSamples
            ? { useAllSamples: true, vlmMode, confidenceThreshold: 0.25, useRuleBase: true }
            : {
                useAllSamples: false,
                vlmMode,
                confidenceThreshold: 0.25,
                useRuleBase: true,
                items: queuedUploads.map((u) => ({
                  filename: u.filename,
                  imageBase64: u.imageBase64,
                  mimeType: u.mimeType,
                  productCategory: category,
                })),
              },
        ),
      });
      const data = await resp.json();
      if (!resp.ok) {
        throw new Error(data.error || `Batch request failed (${resp.status})`);
      }
      setRows((data.summary_rows ?? []) as BatchRow[]);
      setStatusMessage(`Completed 5-stage inspection across ${data.total_images} industrial units.`);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Batch execution error.');
    } finally {
      setLoading(false);
    }
  };

  const handleExportCsv = () => {
    if (rows.length === 0) return;
    const csv = generateCsvReport(rows);
    const blob = new Blob([csv], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'industrial_defect_batch_report.csv';
    a.click();
    URL.revokeObjectURL(url);
    setStatusMessage('Downloaded industrial_defect_batch_report.csv');
  };

  const handleExportPdf = () => {
    if (rows.length === 0) return;
    const doc = new jsPDF({ unit: 'pt', format: 'a4' });
    const pageW = doc.internal.pageSize.getWidth();
    let y = 44;

    doc.setFont('helvetica', 'bold');
    doc.setFontSize(14);
    doc.setTextColor(15, 23, 42);
    doc.text('Multi-Modal Vision-Language Industrial Defect Inspection Report', 40, y);

    y += 16;
    doc.setFont('helvetica', 'normal');
    doc.setFontSize(8.5);
    doc.setTextColor(71, 85, 105);
    const passCount = rows.filter((r) => r.recommended_action === 'pass').length;
    const reworkCount = rows.filter(
      (r) => r.recommended_action === 'rework' || r.recommended_action === 'escalate',
    ).length;
    const rejectCount = rows.filter((r) => r.recommended_action === 'reject').length;
    doc.text(
      `Generated: ${new Date().toISOString().slice(0, 16).replace('T', ' ')} UTC  |  Units: ${rows.length}  |  Pass: ${passCount}  |  Rework/Escalate: ${reworkCount}  |  Reject: ${rejectCount}`,
      40,
      y,
    );

    y += 14;
    doc.setDrawColor(203, 213, 225);
    doc.line(40, y, pageW - 40, y);
    y += 20;

    rows.forEach((row, index) => {
      if (y > 740) {
        doc.addPage();
        y = 48;
      }
      doc.setFont('helvetica', 'bold');
      doc.setFontSize(10);
      doc.setTextColor(15, 23, 42);
      const postFlag = row.post_check_applied ? ' [Post-Check]' : '';
      doc.text(
        `${index + 1}. ${row.filename}   |   Severity: ${row.severity}${postFlag}   |   Action: ${row.recommended_action}`,
        40,
        y,
      );
      y += 13;

      doc.setFont('helvetica', 'normal');
      doc.setFontSize(8.5);
      doc.setTextColor(51, 65, 85);
      doc.text(
        `Category: ${row.product_category}  |  Defect: ${row.primary_defect}  |  Area: ${row.total_area_percent.toFixed(2)}%  |  Conf: ${(row.confidence * 100).toFixed(1)}%  |  Latency: ${row.total_ms.toFixed(1)} ms (Pre ${row.preprocessing_ms}/YOLO ${row.yolo_ms}/Fus ${row.fusion_ms}/VLM ${row.vlm_ms})`,
        40,
        y,
      );
      y += 12;

      const wrapped = doc.splitTextToSize(`${row.sop_compliance_verdict} — ${row.description}`, pageW - 80);
      doc.text(wrapped, 40, y);
      y += wrapped.length * 11 + 10;
    });

    doc.save('industrial_defect_inspection_report.pdf');
    setStatusMessage('Downloaded industrial_defect_inspection_report.pdf');
  };

  const passUnits = rows.filter((r) => r.recommended_action === 'pass').length;
  const reworkUnits = rows.filter(
    (r) => r.recommended_action === 'rework' || r.recommended_action === 'escalate',
  ).length;
  const rejectUnits = rows.filter((r) => r.recommended_action === 'reject').length;

  return (
    <div className="space-y-6">
      <div className="rounded-lg border border-slate-200 bg-white p-5">
        <div className="flex flex-col gap-4 lg:flex-row lg:items-end lg:justify-between">
          <div className="grid flex-1 grid-cols-1 gap-4 sm:grid-cols-3">
            <div>
              <label htmlFor="batch-category" className="block text-xs font-medium text-slate-700">
                Default Category (for Uploaded Files)
              </label>
              <select
                id="batch-category"
                value={category}
                onChange={(e) => setCategory(e.target.value as ProductCategory)}
                className="mt-1.5 w-full rounded-md border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900"
              >
                <option value="metal_surface">Metal Surface &amp; Castings (NEU-DET)</option>
                <option value="pcb_assembly">PCB Electronic Assembly (IPC-A-610)</option>
                <option value="textile_bottle">VisA / Textile &amp; Containers</option>
              </select>
            </div>

            <div>
              <label htmlFor="batch-vlm-mode" className="block text-xs font-medium text-slate-700">
                VLM Inference Backend
              </label>
              <select
                id="batch-vlm-mode"
                value={vlmMode}
                onChange={(e) => setVlmMode(e.target.value as VlmMode)}
                className="mt-1.5 w-full rounded-md border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900"
              >
                <option value="demo">Demo Mode (Fast Deterministic)</option>
                <option value="gemini">Gemini Vision API</option>
              </select>
            </div>

            <div>
              <span className="block text-xs font-medium text-slate-700">Upload Batch Images</span>
              <label
                htmlFor="batch-file-input"
                className="mt-1.5 flex cursor-pointer items-center justify-center gap-2 rounded-md border border-slate-300 bg-slate-50 px-3 py-2 text-sm font-medium text-slate-800 transition-colors hover:bg-slate-100"
              >
                <FolderOpen className="h-4 w-4 text-slate-600" aria-hidden="true" />
                <span className="truncate">
                  {queuedUploads.length > 0 ? `${queuedUploads.length} file(s) queued` : 'Choose Images…'}
                </span>
                <input
                  id="batch-file-input"
                  type="file"
                  multiple
                  accept="image/png,image/jpeg,image/webp"
                  className="sr-only"
                  onChange={(e) => void handleMultiFileUpload(e.target.files)}
                />
              </label>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {queuedUploads.length > 0 && (
              <>
                <button
                  type="button"
                  disabled={loading}
                  onClick={() => void runBatch(false)}
                  className="inline-flex items-center gap-1.5 rounded-md bg-blue-700 px-4 py-2 text-sm font-medium text-white whitespace-nowrap hover:bg-blue-800 disabled:opacity-60"
                >
                  <Play className="h-4 w-4" aria-hidden="true" />
                  Inspect Queued ({queuedUploads.length})
                </button>
                <button
                  type="button"
                  onClick={() => setQueuedUploads([])}
                  aria-label="Clear uploaded batch queue"
                  className="inline-flex items-center gap-1 rounded-md border border-slate-300 bg-white px-3 py-2 text-sm text-slate-700 hover:bg-slate-50"
                >
                  <Trash2 className="h-4 w-4" aria-hidden="true" />
                </button>
              </>
            )}

            <button
              type="button"
              disabled={loading}
              onClick={() => void runBatch(true)}
              className={`inline-flex items-center gap-2 rounded-md px-4 py-2 text-sm font-medium whitespace-nowrap transition-colors disabled:opacity-60 ${
                queuedUploads.length === 0
                  ? 'bg-blue-700 text-white hover:bg-blue-800'
                  : 'border border-slate-300 bg-white text-slate-800 hover:bg-slate-50'
              }`}
            >
              <Play className="h-4 w-4" aria-hidden="true" />
              {loading ? 'Processing Batch…' : `Run Sample Batch (${samples.length} Units)`}
            </button>
          </div>
        </div>

        {error && (
          <div role="alert" className="mt-4 rounded-md border border-red-200 bg-red-50 px-3 py-2 text-xs text-red-800">
            {error}
          </div>
        )}
        {statusMessage && (
          <p className="mt-3 text-xs font-medium text-emerald-700" role="status">
            ✓ {statusMessage}
          </p>
        )}
      </div>

      {rows.length > 0 ? (
        <div className="rounded-lg border border-slate-200 bg-white">
          <div className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-200 px-5 py-3.5">
            <div className="flex flex-wrap items-center gap-3 text-xs text-slate-600">
              <span className="font-semibold text-slate-900">Batch Summary</span>
              <span aria-hidden="true">·</span>
              <span className="font-mono tabular-nums">{rows.length} total</span>
              <span aria-hidden="true">·</span>
              <span className="font-mono tabular-nums text-emerald-700">{passUnits} pass</span>
              <span aria-hidden="true">·</span>
              <span className="font-mono tabular-nums text-amber-700">{reworkUnits} rework/escalate</span>
              <span aria-hidden="true">·</span>
              <span className="font-mono tabular-nums text-red-700">{rejectUnits} reject</span>
            </div>
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={handleExportCsv}
                className="inline-flex items-center gap-1.5 rounded-md border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-800 whitespace-nowrap hover:bg-slate-50"
              >
                <FileSpreadsheet className="h-3.5 w-3.5" aria-hidden="true" />
                Export CSV
              </button>
              <button
                type="button"
                onClick={handleExportPdf}
                className="inline-flex items-center gap-1.5 rounded-md bg-slate-900 px-3 py-1.5 text-xs font-medium text-white whitespace-nowrap hover:bg-slate-800"
              >
                <FileText className="h-3.5 w-3.5" aria-hidden="true" />
                Export PDF Report
              </button>
            </div>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full border-collapse text-left text-xs">
              <thead>
                <tr className="border-b border-slate-200 bg-slate-50 text-slate-600">
                  <th className="px-4 py-2.5 font-medium">Specimen</th>
                  <th className="px-4 py-2.5 font-medium">Category</th>
                  <th className="px-4 py-2.5 font-medium">Primary Defect</th>
                  <th className="px-4 py-2.5 text-right font-medium">Area %</th>
                  <th className="px-4 py-2.5 font-medium">Severity</th>
                  <th className="px-4 py-2.5 font-medium">Action</th>
                  <th className="px-4 py-2.5 font-medium">Post-Check</th>
                  <th className="px-4 py-2.5 text-right font-medium">Total ms</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-200">
                {rows.map((row) => {
                  const sev = severityGlyph(row.severity);
                  const act = actionGlyph(row.recommended_action);
                  return (
                    <tr key={`${row.filename}-${row.total_ms}`} className="hover:bg-slate-50">
                      <td className="px-4 py-2.5 font-mono font-medium text-slate-900">{row.filename}</td>
                      <td className="px-4 py-2.5 text-slate-600">{row.product_category}</td>
                      <td className="px-4 py-2.5 capitalize text-slate-800">
                        {row.primary_defect.replace(/_/g, ' ')}
                      </td>
                      <td className="px-4 py-2.5 text-right font-mono tabular-nums text-slate-700">
                        {row.total_area_percent.toFixed(2)}%
                      </td>
                      <td className={`px-4 py-2.5 font-medium whitespace-nowrap ${sev.colorClass}`}>
                        <span aria-hidden="true" className="mr-1">
                          {sev.symbol}
                        </span>
                        {sev.label}
                      </td>
                      <td className={`px-4 py-2.5 font-medium whitespace-nowrap ${act.colorClass}`}>
                        <span aria-hidden="true" className="mr-1">
                          {act.symbol}
                        </span>
                        {act.label}
                      </td>
                      <td className="px-4 py-2.5 font-mono text-[11px] text-slate-600">
                        {row.post_check_applied ? 'Enforced' : '—'}
                      </td>
                      <td className="px-4 py-2.5 text-right font-mono tabular-nums text-slate-600">
                        {row.total_ms.toFixed(1)} ms
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      ) : (
        <div className="flex flex-col items-center justify-center rounded-lg border border-dashed border-slate-300 bg-white px-6 py-14 text-center">
          <Download className="h-6 w-6 text-slate-400" aria-hidden="true" />
          <h3 className="mt-3 text-sm font-semibold text-slate-900">No batch inspection results yet</h3>
          <p className="mt-1 max-w-md text-xs text-slate-500">
            Upload multiple industrial part images or run the full 10-specimen synthetic benchmark batch to
            generate exportable CSV and formatted PDF quality assurance reports.
          </p>
        </div>
      )}
    </div>
  );
}
