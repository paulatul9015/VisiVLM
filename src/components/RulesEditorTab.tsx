import { useEffect, useState } from 'react';
import { RotateCcw, Save } from 'lucide-react';
import type { InspectionRulesDoc } from '../types/inspection';

export function RulesEditorTab() {
  const [yamlContent, setYamlContent] = useState('');
  const [parsed, setParsed] = useState<InspectionRulesDoc | null>(null);
  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [savedNotice, setSavedNotice] = useState<string | null>(null);

  const loadRules = async () => {
    setLoading(true);
    setError(null);
    try {
      const resp = await fetch('/api/rules');
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.error || 'Failed to load SOP rules');
      setYamlContent(data.yaml_content ?? '');
      setParsed(data.parsed ?? null);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to load inspection_rules.yaml');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    void loadRules();
  }, []);

  const handleSave = async () => {
    setError(null);
    setSavedNotice(null);
    setSaving(true);
    try {
      const resp = await fetch('/api/rules', {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ yaml_content: yamlContent }),
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.error || 'Failed to save YAML rules');
      setParsed(data.parsed ?? null);
      setSavedNotice('Saved Rule Base R (configs/inspection_rules.yaml) — live thresholds and post-check rules updated.');
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Invalid YAML syntax.');
    } finally {
      setSaving(false);
    }
  };

  const handleReset = async () => {
    setError(null);
    setSavedNotice(null);
    setSaving(true);
    try {
      const resp = await fetch('/api/rules/reset', { method: 'POST' });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.error || 'Reset failed');
      setYamlContent(data.yaml_content ?? '');
      setParsed(data.parsed ?? null);
      setSavedNotice('Restored default Rule Base R industrial SOP rules.');
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to reset rules.');
    } finally {
      setSaving(false);
    }
  };

  return (
    <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
      <div className="rounded-lg border border-slate-200 bg-white xl:col-span-8">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-200 px-5 py-3.5">
          <div>
            <h2 className="text-sm font-semibold text-slate-900">Rule Base R · configs/inspection_rules.yaml</h2>
            <p className="text-xs text-slate-500">
              Controls Stage 3 prompt retrieval and Stage 5 deterministic always_critical severity post-check.
            </p>
          </div>
          <div className="flex items-center gap-2">
            <button
              type="button"
              disabled={saving || loading}
              onClick={() => void handleReset()}
              className="inline-flex items-center gap-1.5 rounded-md border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 whitespace-nowrap hover:bg-slate-50 disabled:opacity-60"
            >
              <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />
              Reset Defaults
            </button>
            <button
              type="button"
              disabled={saving || loading}
              onClick={() => void handleSave()}
              className="inline-flex items-center gap-1.5 rounded-md bg-blue-700 px-4 py-1.5 text-xs font-medium text-white whitespace-nowrap hover:bg-blue-800 disabled:opacity-60"
            >
              <Save className="h-3.5 w-3.5" aria-hidden="true" />
              {saving ? 'Saving…' : 'Save Rules'}
            </button>
          </div>
        </div>

        <div className="p-4">
          {error && (
            <div role="alert" className="mb-3 rounded-md border border-red-200 bg-red-50 px-3 py-2 text-xs text-red-800">
              {error}
            </div>
          )}
          {savedNotice && (
            <div role="status" className="mb-3 rounded-md border border-emerald-200 bg-emerald-50 px-3 py-2 text-xs text-emerald-800">
              ✓ {savedNotice}
            </div>
          )}
          <label htmlFor="sop-yaml-editor" className="sr-only">
            Inspection rules YAML content
          </label>
          <textarea
            id="sop-yaml-editor"
            value={yamlContent}
            onChange={(e) => setYamlContent(e.target.value)}
            spellCheck={false}
            rows={24}
            className="w-full rounded-md border border-slate-300 bg-slate-50 p-3.5 font-mono text-xs leading-relaxed text-slate-900 focus:border-blue-600 focus:bg-white focus:outline-none focus:ring-2 focus:ring-blue-600/20"
          />
        </div>
      </div>

      <div className="space-y-4 xl:col-span-4">
        <div className="rounded-lg border border-slate-200 bg-white p-5">
          <h3 className="text-sm font-semibold text-slate-900">Active Rule Base R Summary</h3>
          {parsed ? (
            <div className="mt-3 space-y-4">
              <div className="text-xs text-slate-600">
                Version <span className="font-mono text-slate-900">{parsed.version}</span> · Default T:{' '}
                <span className="font-mono tabular-nums text-slate-900">
                  {parsed.default_confidence_threshold}
                </span>
              </div>

              <div className="divide-y divide-slate-200 border-t border-slate-200">
                {Object.entries(parsed.categories ?? {}).map(([key, cfg]) => (
                  <div key={key} className="py-3">
                    <div className="text-xs font-semibold text-slate-900">{cfg.display_name}</div>
                    <div className="mt-0.5 text-[11px] text-slate-500">
                      {cfg.standard} · Criticality: {cfg.surface_criticality}
                    </div>
                    <ul className="mt-2 space-y-1.5 text-xs text-slate-700">
                      {Object.entries(cfg.defects ?? {}).map(([dKey, dRule]) => (
                        <li key={dKey} className="flex items-center justify-between gap-2 font-mono text-[11px]">
                          <span className="truncate text-slate-900">{dKey}</span>
                          <span className="shrink-0 tabular-nums">
                            {dRule.always_critical ? (
                              <span className="font-semibold text-red-700">✖ always critical</span>
                            ) : (
                              <span className="text-slate-500">
                                ≤{dRule.severity_thresholds?.minor_max_area ?? dRule.max_area_percent}% / ≤
                                {dRule.severity_thresholds?.major_max_area ?? dRule.max_area_percent}%
                              </span>
                            )}
                          </span>
                        </li>
                      ))}
                    </ul>
                  </div>
                ))}
              </div>
            </div>
          ) : (
            <p className="mt-2 text-xs text-slate-500">Loading parsed ruleset…</p>
          )}
        </div>
      </div>
    </div>
  );
}
