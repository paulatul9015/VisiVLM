import { useEffect, useState } from 'react';
import {
  BarChart3,
  Code2,
  FileSliders,
  Layers,
  Menu,
  ScanSearch,
  X,
} from 'lucide-react';
import type { SampleSpecimen } from './types/inspection';
import { LiveInspectionTab } from './components/LiveInspectionTab';
import { BatchExportTab } from './components/BatchExportTab';
import { EvaluationTab } from './components/EvaluationTab';
import { RulesEditorTab } from './components/RulesEditorTab';
import { CodebaseTab } from './components/CodebaseTab';

type TabId = 'live' | 'batch' | 'evaluation' | 'rules' | 'codebase';

const NAV_ITEMS: Array<{
  id: TabId;
  label: string;
  breadcrumb: string;
  subtitle: string;
  icon: typeof ScanSearch;
}> = [
  {
    id: 'live',
    label: 'Live Inspection',
    breadcrumb: 'Live Inspection',
    subtitle:
      'Five-stage Detect-then-Explain pipeline: Preprocessing, YOLO localization, geometric & Rule Base R fusion, MES JSON VLM reasoning, and deterministic post-check.',
    icon: ScanSearch,
  },
  {
    id: 'batch',
    label: 'Batch & Export',
    breadcrumb: 'Batch Inspection & Export',
    subtitle:
      'Run the 5-stage pipeline across multi-unit production lots and export CSV and formatted PDF QA reports.',
    icon: Layers,
  },
  {
    id: 'evaluation',
    label: 'Evaluation Suite',
    breadcrumb: 'Evaluation & Paper Section 5 Tables',
    subtitle:
      "Populates Paper Tables 5.1–5.4: mAP@0.5:0.95, Factual Consistency %, Cohen's κ, Rule Base R ablation, and 5-stage latency (FPS).",
    icon: BarChart3,
  },
  {
    id: 'rules',
    label: 'Rule Base R Editor',
    breadcrumb: 'Rule Base R (SOP Editor)',
    subtitle:
      'Edit configs/inspection_rules.yaml tolerance thresholds and always_critical deterministic post-check rules live.',
    icon: FileSliders,
  },
  {
    id: 'codebase',
    label: 'Python Codebase',
    breadcrumb: 'Python Project Architecture',
    subtitle:
      'Browse the complete FastAPI, YOLOv8, Rule Base R fusion, VLM, VisA/NEU-DET training, Streamlit, and Pytest Python modules.',
    icon: Code2,
  },
];

export default function App() {
  const [activeTab, setActiveTab] = useState<TabId>('live');
  const [samples, setSamples] = useState<SampleSpecimen[]>([]);
  const [geminiConfigured, setGeminiConfigured] = useState(false);
  const [mobileNavOpen, setMobileNavOpen] = useState(false);

  useEffect(() => {
    void (async () => {
      try {
        const [samplesRes, healthRes] = await Promise.all([
          fetch('/api/samples'),
          fetch('/api/health'),
        ]);
        if (samplesRes.ok) {
          const data = await samplesRes.json();
          setSamples((data.samples ?? []) as SampleSpecimen[]);
        }
        if (healthRes.ok) {
          const h = await healthRes.json();
          setGeminiConfigured(Boolean(h.gemini_configured));
        }
      } catch {
        // Handled per-tab when endpoints are called
      }
    })();
  }, []);

  const currentNav = NAV_ITEMS.find((item) => item.id === activeTab) ?? NAV_ITEMS[0];

  const renderSidebarLinks = () => (
    <nav className="flex-1 space-y-1 px-3 py-4" aria-label="Workspace sections">
      {NAV_ITEMS.map((item) => {
        const Icon = item.icon;
        const active = item.id === activeTab;
        return (
          <button
            key={item.id}
            type="button"
            aria-current={active ? 'page' : undefined}
            onClick={() => {
              setActiveTab(item.id);
              setMobileNavOpen(false);
            }}
            className={`flex w-full items-center gap-3 rounded-md px-3 py-2.5 text-sm font-medium whitespace-nowrap transition-colors ${
              active
                ? 'bg-blue-50 text-blue-800'
                : 'text-slate-600 hover:bg-slate-100 hover:text-slate-900'
            }`}
          >
            <Icon
              className={`h-4 w-4 shrink-0 ${active ? 'text-blue-700' : 'text-slate-400'}`}
              aria-hidden="true"
            />
            <span>{item.label}</span>
          </button>
        );
      })}
    </nav>
  );

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900 flex">
      <aside className="hidden w-64 shrink-0 flex-col border-r border-slate-200 bg-white lg:flex">
        <div className="flex h-14 items-center border-b border-slate-200 px-5">
          <span className="font-display text-base font-bold tracking-tight text-slate-900 whitespace-nowrap">
            VisiLang QA
          </span>
        </div>
        {renderSidebarLinks()}
        <div className="border-t border-slate-200 px-5 py-4 text-xs text-slate-500 space-y-1">
          <div className="font-medium text-slate-800">Galgotias University · CSE</div>
          <div className="text-[11px] leading-snug text-slate-600">
            Atul Pal · Sparsh Mavi · Tushar Malhotra (Guide)
          </div>
          <div className="font-mono text-[11px] tabular-nums text-slate-500">
            {samples.length} test specimens · Rule Base R
          </div>
        </div>
      </aside>

      {mobileNavOpen && (
        <div className="fixed inset-0 z-40 flex lg:hidden">
          <div
            className="fixed inset-0 bg-slate-900/40"
            onClick={() => setMobileNavOpen(false)}
            aria-hidden="true"
          />
          <aside className="relative z-50 flex w-64 flex-col bg-white shadow-xl">
            <div className="flex h-14 items-center justify-between border-b border-slate-200 px-5">
              <span className="font-display text-base font-bold text-slate-900">VisiLang QA</span>
              <button
                type="button"
                aria-label="Close navigation menu"
                onClick={() => setMobileNavOpen(false)}
                className="rounded p-1.5 text-slate-500 hover:bg-slate-100"
              >
                <X className="h-4 w-4" />
              </button>
            </div>
            {renderSidebarLinks()}
          </aside>
        </div>
      )}

      <div className="flex min-w-0 flex-1 flex-col">
        <header className="sticky top-0 z-20 flex h-14 items-center justify-between gap-4 border-b border-slate-200 bg-white px-4 sm:px-6">
          <div className="flex items-center gap-3 min-w-0">
            <button
              type="button"
              aria-label="Open navigation menu"
              onClick={() => setMobileNavOpen(true)}
              className="rounded-md p-1.5 text-slate-600 hover:bg-slate-100 lg:hidden"
            >
              <Menu className="h-5 w-5" />
            </button>
            <div className="flex items-center gap-2 truncate text-sm">
              <span className="font-display font-semibold text-slate-900 lg:hidden">VisiLang QA</span>
              <span className="text-slate-300 lg:hidden" aria-hidden="true">
                /
              </span>
              <span className="hidden text-slate-500 lg:inline">Inspection Lab</span>
              <span className="hidden text-slate-300 lg:inline" aria-hidden="true">
                /
              </span>
              <span className="truncate font-medium text-slate-900">{currentNav.breadcrumb}</span>
            </div>
          </div>

          <button
            type="button"
            onClick={() => setActiveTab(activeTab === 'evaluation' ? 'live' : 'evaluation')}
            className="shrink-0 rounded-md border border-slate-300 bg-white px-3.5 py-1.5 text-xs font-medium text-slate-800 whitespace-nowrap transition-colors hover:bg-slate-50"
          >
            {activeTab === 'evaluation' ? 'Open Live Inspector' : 'Open Section 5 Tables'}
          </button>
        </header>

        <main className="mx-auto w-full max-w-[1320px] flex-1 px-4 py-6 sm:px-6">
          <div className="mb-6">
            <h1 className="font-display text-xl font-semibold tracking-tight text-slate-900 sm:text-2xl">
              {currentNav.breadcrumb}
            </h1>
            <p className="mt-1 text-sm text-slate-600">{currentNav.subtitle}</p>
          </div>

          {activeTab === 'live' && (
            <LiveInspectionTab samples={samples} geminiConfigured={geminiConfigured} />
          )}
          {activeTab === 'batch' && <BatchExportTab samples={samples} />}
          {activeTab === 'evaluation' && <EvaluationTab />}
          {activeTab === 'rules' && <RulesEditorTab />}
          {activeTab === 'codebase' && <CodebaseTab />}
        </main>
      </div>
    </div>
  );
}
