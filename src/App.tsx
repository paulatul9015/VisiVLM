import { Component, type ErrorInfo, type ReactNode, useCallback, useEffect, useState } from 'react';
import {
  AlertTriangle,
  BarChart3,
  Code2,
  ExternalLink,
  FileSliders,
  Layers,
  Menu,
  RefreshCw,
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

interface HealthErrorState {
  status?: number;
  message: string;
  checkedAt: string;
}

interface ErrorBoundaryProps {
  children: ReactNode;
}

interface ErrorBoundaryState {
  hasError: boolean;
  errorMessage: string;
}

class AppErrorBoundary extends Component<ErrorBoundaryProps, ErrorBoundaryState> {
  constructor(props: ErrorBoundaryProps) {
    super(props);
    this.state = { hasError: false, errorMessage: '' };
  }

  static getDerivedStateFromError(error: Error): ErrorBoundaryState {
    return {
      hasError: true,
      errorMessage: error?.message || 'An unexpected rendering error occurred.',
    };
  }

  componentDidCatch(error: Error, info: ErrorInfo): void {
    console.error('VisiLang QA boundary caught error:', error, info.componentStack);
  }

  private handleReset = () => {
    this.setState({ hasError: false, errorMessage: '' });
  };

  render() {
    if (this.state.hasError) {
      return (
        <div className="flex min-h-screen items-center justify-center bg-slate-50 p-6 text-slate-900">
          <div
            role="alert"
            className="w-full max-w-xl rounded-lg border border-red-200 bg-white p-6"
          >
            <div className="flex items-start gap-3">
              <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-red-600" aria-hidden="true" />
              <div className="min-w-0 flex-1">
                <h1 className="font-display text-base font-semibold text-slate-900">
                  Workspace Rendering Error
                </h1>
                <p className="mt-1 text-xs leading-relaxed text-slate-600">
                  VisiLang QA encountered an unexpected UI exception. You can recover the session
                  below or verify the backend API status.
                </p>
                <div className="mt-3 rounded border border-slate-200 bg-slate-50 px-3 py-2 font-mono text-xs text-red-800 break-words">
                  {this.state.errorMessage}
                </div>
                <div className="mt-4 flex flex-wrap items-center gap-2">
                  <button
                    type="button"
                    onClick={this.handleReset}
                    className="inline-flex items-center gap-1.5 rounded-md bg-blue-700 px-3.5 py-2 text-xs font-medium text-white hover:bg-blue-800"
                  >
                    <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />
                    Recover Workspace
                  </button>
                  <button
                    type="button"
                    onClick={() => window.location.reload()}
                    className="inline-flex items-center gap-1.5 rounded-md border border-slate-300 bg-white px-3.5 py-2 text-xs font-medium text-slate-800 hover:bg-slate-50"
                  >
                    Reload Page
                  </button>
                  <a
                    href="/api/health"
                    target="_blank"
                    rel="noreferrer"
                    className="inline-flex items-center gap-1 rounded-md border border-slate-300 bg-white px-3 py-2 text-xs font-medium text-slate-700 hover:bg-slate-50"
                  >
                    Check /api/health
                    <ExternalLink className="h-3 w-3" aria-hidden="true" />
                  </a>
                </div>
              </div>
            </div>
          </div>
        </div>
      );
    }
    return this.props.children;
  }
}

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

function AppShell() {
  const [activeTab, setActiveTab] = useState<TabId>('live');
  const [samples, setSamples] = useState<SampleSpecimen[]>([]);
  const [geminiConfigured, setGeminiConfigured] = useState(false);
  const [mobileNavOpen, setMobileNavOpen] = useState(false);
  const [healthError, setHealthError] = useState<HealthErrorState | null>(null);
  const [checkingHealth, setCheckingHealth] = useState(false);
  const [bannerDismissed, setBannerDismissed] = useState(false);

  const checkBackendHealth = useCallback(async () => {
    setCheckingHealth(true);
    const checkedAt = new Date().toLocaleTimeString([], {
      hour: '2-digit',
      minute: '2-digit',
      second: '2-digit',
    });

    try {
      const healthRes = await fetch('/api/health', {
        headers: { Accept: 'application/json' },
      });

      if (!healthRes.ok) {
        setHealthError({
          status: healthRes.status,
          message: `GET /api/health returned HTTP ${healthRes.status} (${healthRes.statusText || 'Error'}).`,
          checkedAt,
        });
        setBannerDismissed(false);
        return;
      }

      const contentType = healthRes.headers.get('content-type') ?? '';
      if (!contentType.includes('application/json')) {
        setHealthError({
          status: healthRes.status,
          message:
            'GET /api/health did not return JSON. Ensure the Node Express server (npm start) is serving API routes instead of a static-only host.',
          checkedAt,
        });
        setBannerDismissed(false);
        return;
      }

      const healthData = await healthRes.json();
      setGeminiConfigured(Boolean(healthData.gemini_configured));
      setHealthError(null);

      try {
        const samplesRes = await fetch('/api/samples');
        if (samplesRes.ok) {
          const data = await samplesRes.json();
          setSamples((data.samples ?? []) as SampleSpecimen[]);
        }
      } catch {
        // Non-blocking: health succeeded; individual tabs handle sample load errors
      }
    } catch (err) {
      const message =
        err instanceof Error && err.message
          ? `Network error contacting /api/health: ${err.message}`
          : 'Unable to reach /api/health. The backend server may be offline or waking up.';
      setHealthError({ message, checkedAt });
      setBannerDismissed(false);
    } finally {
      setCheckingHealth(false);
    }
  }, []);

  useEffect(() => {
    void checkBackendHealth();
  }, [checkBackendHealth]);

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
          {healthError && !bannerDismissed && (
            <div
              role="alert"
              data-testid="health-alert-banner"
              className="mb-6 rounded-lg border border-red-200 bg-red-50 p-4 text-slate-900"
            >
              <div className="flex flex-col gap-3 sm:flex-row sm:items-start sm:justify-between">
                <div className="flex items-start gap-3 min-w-0">
                  <AlertTriangle
                    className="mt-0.5 h-4 w-4 shrink-0 text-red-700"
                    aria-hidden="true"
                  />
                  <div className="min-w-0 space-y-1.5">
                    <div className="flex flex-wrap items-baseline gap-x-2 gap-y-0.5">
                      <h2 className="text-sm font-semibold text-red-900">
                        Backend API Unavailable
                      </h2>
                      <span className="font-mono text-[11px] tabular-nums text-red-700">
                        {healthError.status ? `HTTP ${healthError.status}` : 'CONNECTION_ERROR'} ·
                        checked {healthError.checkedAt}
                      </span>
                    </div>
                    <p className="text-xs text-red-800">{healthError.message}</p>
                    <p className="text-xs text-slate-700">
                      Troubleshooting: on Render, verify the service uses the{' '}
                      <span className="font-mono font-medium text-slate-900">Node</span> runtime (
                      <span className="font-mono">npm install --include=dev &amp;&amp; npm run build</span>{' '}
                      / <span className="font-mono">npm start</span> with{' '}
                      <span className="font-mono">NODE_ENV=production</span>), or wait 30s if a free
                      instance is waking from sleep.
                    </p>
                    <div className="flex flex-wrap items-center gap-x-4 gap-y-1 pt-1 text-xs">
                      <a
                        href="/api/health"
                        target="_blank"
                        rel="noreferrer"
                        className="inline-flex items-center gap-1 font-medium text-red-900 underline underline-offset-2 hover:text-red-700"
                      >
                        Inspect /api/health
                        <ExternalLink className="h-3 w-3" aria-hidden="true" />
                      </a>
                      <a
                        href="/docs"
                        target="_blank"
                        rel="noreferrer"
                        className="inline-flex items-center gap-1 font-medium text-red-900 underline underline-offset-2 hover:text-red-700"
                      >
                        Open FastAPI /docs
                        <ExternalLink className="h-3 w-3" aria-hidden="true" />
                      </a>
                      <button
                        type="button"
                        onClick={() => setActiveTab('codebase')}
                        className="font-medium text-red-900 underline underline-offset-2 hover:text-red-700"
                      >
                        View Deployment &amp; Codebase Files
                      </button>
                    </div>
                  </div>
                </div>

                <div className="flex shrink-0 items-center gap-2 self-start">
                  <button
                    type="button"
                    disabled={checkingHealth}
                    onClick={() => void checkBackendHealth()}
                    className="inline-flex items-center gap-1.5 rounded-md border border-red-300 bg-white px-3 py-1.5 text-xs font-medium text-red-900 whitespace-nowrap hover:bg-red-100/60 disabled:opacity-60"
                  >
                    <RefreshCw
                      className={`h-3.5 w-3.5 ${checkingHealth ? 'animate-spin' : ''}`}
                      aria-hidden="true"
                    />
                    {checkingHealth ? 'Checking…' : 'Retry Connection'}
                  </button>
                  <button
                    type="button"
                    aria-label="Dismiss backend connectivity alert"
                    onClick={() => setBannerDismissed(true)}
                    className="rounded p-1.5 text-red-700 hover:bg-red-100"
                  >
                    <X className="h-4 w-4" aria-hidden="true" />
                  </button>
                </div>
              </div>
            </div>
          )}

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

export default function App() {
  return (
    <AppErrorBoundary>
      <AppShell />
    </AppErrorBoundary>
  );
}
