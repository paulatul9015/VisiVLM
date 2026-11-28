import { useEffect, useState } from 'react';
import { Check, Copy, FileCode2 } from 'lucide-react';
import type { ProjectFileEntry } from '../types/inspection';

export function CodebaseTab() {
  const [files, setFiles] = useState<ProjectFileEntry[]>([]);
  const [selectedPath, setSelectedPath] = useState<string>('README.md');
  const [content, setContent] = useState<string>('');
  const [loadingFile, setLoadingFile] = useState(false);
  const [copied, setCopied] = useState(false);

  useEffect(() => {
    void (async () => {
      const resp = await fetch('/api/project/files');
      if (!resp.ok) return;
      const data = await resp.json();
      const list = (data.files ?? []) as ProjectFileEntry[];
      setFiles(list);
      if (list.length > 0 && !list.some((f) => f.path === selectedPath)) {
        setSelectedPath(list[0].path);
      }
    })();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    if (!selectedPath) return;
    setLoadingFile(true);
    void (async () => {
      try {
        const resp = await fetch(`/api/project/file?path=${encodeURIComponent(selectedPath)}`);
        const data = await resp.json();
        setContent(resp.ok ? String(data.content ?? '') : `Error: ${data.error}`);
      } finally {
        setLoadingFile(false);
      }
    })();
  }, [selectedPath]);

  const handleCopy = async () => {
    await navigator.clipboard.writeText(content);
    setCopied(true);
    setTimeout(() => setCopied(false), 1800);
  };

  const groups = Array.from(new Set(files.map((f) => f.group)));

  return (
    <div className="space-y-6">
      {/* Quickstart Runbook */}
      <div className="rounded-lg border border-slate-200 bg-white p-5">
        <h2 className="text-sm font-semibold text-slate-900">
          Standalone Python Project Execution (FastAPI + YOLOv8 + Streamlit)
        </h2>
        <div className="mt-3 grid grid-cols-1 gap-4 md:grid-cols-3">
          <div>
            <div className="text-xs font-medium text-slate-700">1. Install &amp; Generate Data</div>
            <pre className="mt-1.5 overflow-x-auto rounded border border-slate-200 bg-slate-50 p-2.5 font-mono text-[11px] text-slate-800">
{`python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python3 scripts/generate_sample_data.py`}
            </pre>
          </div>
          <div>
            <div className="text-xs font-medium text-slate-700">2. Run Tests &amp; FastAPI</div>
            <pre className="mt-1.5 overflow-x-auto rounded border border-slate-200 bg-slate-50 p-2.5 font-mono text-[11px] text-slate-800">
{`pytest -v
uvicorn app.main:app --port 8000 --reload`}
            </pre>
          </div>
          <div>
            <div className="text-xs font-medium text-slate-700">3. Launch Streamlit / Fine-Tune</div>
            <pre className="mt-1.5 overflow-x-auto rounded border border-slate-200 bg-slate-50 p-2.5 font-mono text-[11px] text-slate-800">
{`streamlit run ui/dashboard.py
python3 scripts/train_yolo.py --dataset neu-det`}
            </pre>
          </div>
        </div>
      </div>

      {/* File Tree + Source Viewer */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <aside className="rounded-lg border border-slate-200 bg-white p-3 lg:col-span-4" aria-label="Python project files">
          <div className="space-y-4">
            {groups.map((group) => (
              <div key={group}>
                <div className="px-2 text-[11px] font-semibold text-slate-500">{group}</div>
                <ul className="mt-1 space-y-0.5">
                  {files
                    .filter((f) => f.group === group)
                    .map((file) => {
                      const active = file.path === selectedPath;
                      return (
                        <li key={file.path}>
                          <button
                            type="button"
                            onClick={() => setSelectedPath(file.path)}
                            className={`flex w-full items-center justify-between rounded px-2.5 py-1.5 text-left text-xs transition-colors ${
                              active
                                ? 'bg-blue-50 font-medium text-blue-800'
                                : 'text-slate-700 hover:bg-slate-50 hover:text-slate-900'
                            }`}
                          >
                            <span className="flex items-center gap-2 truncate font-mono">
                              <FileCode2 className="h-3.5 w-3.5 shrink-0 text-slate-400" aria-hidden="true" />
                              <span className="truncate">{file.path}</span>
                            </span>
                            <span className="ml-2 shrink-0 font-mono text-[10px] tabular-nums text-slate-400">
                              {(file.size_bytes / 1024).toFixed(1)}KB
                            </span>
                          </button>
                        </li>
                      );
                    })}
                </ul>
              </div>
            ))}
          </div>
        </aside>

        <section className="overflow-hidden rounded-lg border border-slate-200 bg-white lg:col-span-8">
          <div className="flex items-center justify-between border-b border-slate-200 px-4 py-2.5">
            <span className="font-mono text-xs font-medium text-slate-900">{selectedPath}</span>
            <button
              type="button"
              onClick={() => void handleCopy()}
              className="inline-flex items-center gap-1.5 rounded border border-slate-300 bg-white px-2.5 py-1 text-xs font-medium text-slate-700 hover:bg-slate-50"
            >
              {copied ? (
                <Check className="h-3.5 w-3.5 text-emerald-700" aria-hidden="true" />
              ) : (
                <Copy className="h-3.5 w-3.5" aria-hidden="true" />
              )}
              {copied ? 'Copied' : 'Copy File'}
            </button>
          </div>
          <pre className="max-h-[560px] overflow-auto bg-slate-50 p-4 font-mono text-xs leading-relaxed text-slate-800">
            {loadingFile ? 'Loading source file…' : content}
          </pre>
        </section>
      </div>
    </div>
  );
}
