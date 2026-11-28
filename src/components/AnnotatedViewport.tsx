import { useEffect, useRef, useState } from 'react';
import type { DefectBox } from '../types/inspection';

interface AnnotatedViewportProps {
  imageUrl: string | null;
  imageWidth: number;
  imageHeight: number;
  detections: DefectBox[];
  filename: string;
}

const DEFECT_COLORS: Record<string, string> = {
  crack: '#DC2626',
  missing_component: '#DC2626',
  crazing: '#DC2626',
  solder_bridge: '#EA580C',
  scratch: '#D97706',
  inclusion: '#D97706',
  dent: '#2563EB',
  stain: '#7C3AED',
  pitting: '#B45309',
};

function DefectCropPreview({
  imageUrl,
  box,
  imgWidth,
  imgHeight,
}: {
  imageUrl: string;
  box: DefectBox;
  imgWidth: number;
  imgHeight: number;
}) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => {
      const [x1, y1, x2, y2] = box.bbox_xyxy;
      const scaleX = img.naturalWidth / Math.max(1, imgWidth);
      const scaleY = img.naturalHeight / Math.max(1, imgHeight);
      const pad = 16;
      const sx = Math.max(0, x1 * scaleX - pad);
      const sy = Math.max(0, y1 * scaleY - pad);
      const sw = Math.min(img.naturalWidth - sx, (x2 - x1) * scaleX + pad * 2);
      const sh = Math.min(img.naturalHeight - sy, (y2 - y1) * scaleY + pad * 2);
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      ctx.drawImage(img, sx, sy, Math.max(1, sw), Math.max(1, sh), 0, 0, canvas.width, canvas.height);
    };
    img.src = imageUrl;
  }, [imageUrl, box, imgWidth, imgHeight]);

  return (
    <canvas
      ref={canvasRef}
      width={140}
      height={92}
      aria-label={`Zoomed crop for ${box.defect_class}`}
      className="h-[72px] w-[108px] shrink-0 rounded border border-slate-200 bg-slate-100 object-cover"
    />
  );
}

export function AnnotatedViewport({
  imageUrl,
  imageWidth,
  imageHeight,
  detections,
  filename,
}: AnnotatedViewportProps) {
  const [hoveredId, setHoveredId] = useState<string | null>(null);
  const [imgError, setImgError] = useState(false);

  useEffect(() => {
    setImgError(false);
  }, [imageUrl]);

  if (!imageUrl) {
    return (
      <div className="flex h-72 items-center justify-center rounded-lg border border-dashed border-slate-300 bg-white text-sm text-slate-500">
        Select a specimen or upload an industrial image to inspect.
      </div>
    );
  }

  return (
    <div className="space-y-4">
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <div className="overflow-hidden rounded-lg border border-slate-200 bg-white">
          <div className="flex h-10 items-center justify-between gap-2 border-b border-slate-200 px-4 text-xs text-slate-600">
            <span className="shrink-0 whitespace-nowrap font-medium text-slate-900">Original Frame</span>
            <span
              className="truncate font-mono tabular-nums text-slate-500"
              title={`${filename} · ${imageWidth}×${imageHeight}px`}
            >
              {filename} · {imageWidth}×{imageHeight}
            </span>
          </div>
          <div className="relative aspect-[3/2] w-full bg-slate-100">
            {imgError ? (
              <div className="flex h-full w-full items-center justify-center text-xs text-slate-500">
                Unable to render frame preview
              </div>
            ) : (
              <img
                src={imageUrl}
                alt={`Original optical frame for ${filename}`}
                referrerPolicy="no-referrer"
                onError={() => setImgError(true)}
                className="h-full w-full object-contain"
              />
            )}
          </div>
        </div>

        <div className="overflow-hidden rounded-lg border border-slate-200 bg-white">
          <div className="flex h-10 items-center justify-between gap-2 border-b border-slate-200 px-4 text-xs text-slate-600">
            <span className="shrink-0 whitespace-nowrap font-medium text-slate-900">YOLOv8 Overlay</span>
            <span className="shrink-0 whitespace-nowrap font-mono tabular-nums text-slate-500">
              {detections.length} {detections.length === 1 ? 'region' : 'regions'} localized
            </span>
          </div>
          <div className="relative aspect-[3/2] w-full bg-slate-100" data-testid="yolo-overlay-stage">
            {!imgError && (
              <img
                src={imageUrl}
                alt={`YOLOv8 annotated inspection frame for ${filename}`}
                referrerPolicy="no-referrer"
                className="h-full w-full object-contain"
              />
            )}
            <svg
              viewBox={`0 0 ${Math.max(1, imageWidth)} ${Math.max(1, imageHeight)}`}
              preserveAspectRatio="xMidYMid meet"
              className="pointer-events-none absolute inset-0 h-full w-full"
              aria-hidden="true"
            >
              {detections.map((det) => {
                const [x1, y1, x2, y2] = det.bbox_xyxy;
                const w = Math.max(4, x2 - x1);
                const h = Math.max(4, y2 - y1);
                const stroke = DEFECT_COLORS[det.defect_class] ?? '#DC2626';
                const isActive = hoveredId === det.defect_id;
                const labelText = `${det.defect_class.replace(/_/g, ' ')} ${(det.confidence * 100).toFixed(0)}%`;
                const labelW = Math.max(82, labelText.length * 6.8 + 12);
                const labelY = Math.max(2, y1 - 20);

                return (
                  <g key={det.defect_id}>
                    <rect
                      x={x1}
                      y={y1}
                      width={w}
                      height={h}
                      fill={stroke}
                      fillOpacity={isActive ? 0.22 : 0.1}
                      stroke={stroke}
                      strokeWidth={isActive ? 3.5 : 2.5}
                    />
                    <rect x={x1} y={labelY} width={labelW} height={18} fill={stroke} rx={2} />
                    <text
                      x={x1 + 6}
                      y={labelY + 13}
                      fill="#FFFFFF"
                      fontSize="11"
                      fontFamily="JetBrains Mono, monospace"
                      fontWeight="600"
                    >
                      {labelText}
                    </text>
                  </g>
                );
              })}
            </svg>
            {detections.length === 0 && (
              <div className="pointer-events-none absolute bottom-3 left-3 rounded bg-slate-900/80 px-2.5 py-1 font-mono text-xs text-white">
                ✓ D = ∅ above confidence threshold T (Step 3 Early-Exit)
              </div>
            )}
          </div>
        </div>
      </div>

      {detections.length > 0 && (
        <div className="rounded-lg border border-slate-200 bg-white">
          <div className="border-b border-slate-200 px-4 py-2.5 text-xs font-medium text-slate-900">
            Stage 3 Extracted Defect Regions &amp; Geometric Descriptors
          </div>
          <div className="divide-y divide-slate-200">
            {detections.map((det) => (
              <div
                key={det.defect_id}
                onMouseEnter={() => setHoveredId(det.defect_id)}
                onMouseLeave={() => setHoveredId(null)}
                className="flex flex-wrap items-center gap-4 px-4 py-3 transition-colors hover:bg-slate-50"
              >
                <DefectCropPreview
                  imageUrl={imageUrl}
                  box={det}
                  imgWidth={imageWidth}
                  imgHeight={imageHeight}
                />
                <div className="min-w-[220px] flex-1 space-y-1">
                  <div className="flex items-center gap-2 text-sm font-semibold text-slate-900">
                    <span className="capitalize">{det.defect_class.replace(/_/g, ' ')}</span>
                    <span className="text-slate-300" aria-hidden="true">
                      ·
                    </span>
                    <span className="font-mono text-xs font-normal text-slate-500">
                      {det.defect_id}
                    </span>
                    <span className="text-slate-300" aria-hidden="true">
                      ·
                    </span>
                    <span className="font-mono text-xs font-normal text-blue-700">
                      {det.position}
                    </span>
                  </div>
                  <div className="flex flex-wrap items-center gap-x-4 gap-y-1 font-mono text-xs tabular-nums text-slate-600">
                    <span>BBox: [{det.bbox_xyxy.join(', ')}]</span>
                    <span>Area: {det.area_percent.toFixed(2)}%</span>
                    <span>Aspect: {det.aspect_ratio.toFixed(2)}</span>
                    <span>Conf: {(det.confidence * 100).toFixed(1)}%</span>
                  </div>
                </div>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
