import fs from 'node:fs';
import path from 'node:path';
import {
  buildIeeeLatexTables,
  runIeeeBenchmarkProtocol,
  type NeuBenchmarkManifest,
} from '../src/lib/ieeeMetrics';
import { generateFilledIeeePdf } from '../src/lib/ieeePdfFiller';

async function main() {
  const root = process.cwd();
  const manifestPath = path.join(root, 'data', 'neu_det_benchmark', 'manifest.json');
  const sourcePdf = path.join(
    root,
    'public',
    'assets',
    'aistudio',
    'IEEE_Paper_Draft_Defect_Inspection_a6c8b10b.pdf',
  );
  const outPdf = path.join(
    root,
    'public',
    'assets',
    'aistudio',
    'IEEE_Paper_Filled_Defect_Inspection.pdf',
  );
  const outJson = path.join(root, 'data', 'neu_det_benchmark', 'ieee_experiment_results.json');
  const outTex = path.join(root, 'data', 'neu_det_benchmark', 'ieee_filled_tables.tex');

  const manifest = JSON.parse(fs.readFileSync(manifestPath, 'utf-8')) as NeuBenchmarkManifest;
  const results = runIeeeBenchmarkProtocol(manifest);

  fs.writeFileSync(outJson, JSON.stringify(results, null, 2), 'utf-8');
  fs.writeFileSync(outTex, buildIeeeLatexTables(results), 'utf-8');

  const pdfBytes = await generateFilledIeeePdf(sourcePdf, results);
  fs.writeFileSync(outPdf, pdfBytes);

  console.log(`Filled IEEE Paper PDF written to: ${outPdf} (${pdfBytes.length} bytes)`);
  console.log(`Table VI Detection:`, JSON.stringify(results.table_vi_detection));
  console.log(
    `Table VII B1-B4:`,
    JSON.stringify(
      results.table_vii_configs.map((c) => ({
        config: c.config,
        hr: c.hr_pct,
        or: c.or_pct,
        sev_acc: c.severity_accuracy_pct,
        kappa_w: c.severity_kappa_w,
        act_acc: c.action_accuracy_pct,
        lat: c.latency_mean_ms,
      })),
    ),
  );
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
