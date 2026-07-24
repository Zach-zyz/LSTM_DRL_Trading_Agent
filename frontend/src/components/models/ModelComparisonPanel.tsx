import { useState } from "react";
import { useModelReports } from "../../hooks/useModelReports";
import { ConfusionMatrix } from "./ConfusionMatrix";

export function ModelComparisonPanel() {
  const { data, isLoading, error } = useModelReports();
  const [selected, setSelected] = useState<string | null>(null);

  if (isLoading) return <p>Loading model comparison…</p>;
  if (error) return <p>Failed to load models: {(error as Error).message}</p>;
  if (!data || data.models.length === 0) {
    return <p style={{ color: "#898781" }}>No baseline reports found — run scripts/run_baselines.py</p>;
  }

  const classNames = Object.entries(data.label_map)
    .sort((a, b) => a[1] - b[1])
    .map(([name]) => name);

  const selectedEntry = data.models.find((m) => m.model_name === selected);

  return (
    <div>
      <table style={{ borderCollapse: "collapse", width: "100%", fontSize: 13 }}>
        <thead>
          <tr style={{ borderBottom: "1px solid #e1e0d9" }}>
            <th style={{ textAlign: "left", padding: 6 }}>model</th>
            <th style={{ textAlign: "right", padding: 6 }}>accuracy</th>
            <th style={{ textAlign: "right", padding: 6 }}>balanced acc.</th>
            <th style={{ textAlign: "right", padding: 6 }}>macro F1</th>
          </tr>
        </thead>
        <tbody>
          {data.models.map((entry) => (
            <tr
              key={entry.model_name}
              onClick={() => setSelected(entry.model_name === selected ? null : entry.model_name)}
              style={{
                cursor: "pointer",
                background: entry.model_name === selected ? "#cde2fb" : undefined,
                borderBottom: "1px solid #e1e0d9",
              }}
            >
              <td style={{ padding: 6 }}>{entry.model_name}</td>
              <td style={{ padding: 6, textAlign: "right", fontVariantNumeric: "tabular-nums" }}>
                {entry.report.accuracy.toFixed(4)}
              </td>
              <td style={{ padding: 6, textAlign: "right", fontVariantNumeric: "tabular-nums" }}>
                {entry.report.balanced_accuracy.toFixed(4)}
              </td>
              <td style={{ padding: 6, textAlign: "right", fontVariantNumeric: "tabular-nums" }}>
                {entry.report.macro_f1.toFixed(4)}
              </td>
            </tr>
          ))}
        </tbody>
      </table>

      {selectedEntry && (
        <div style={{ marginTop: 16 }}>
          <h4 style={{ margin: "0 0 8px 0" }}>{selectedEntry.model_name} — confusion matrix (val)</h4>
          <ConfusionMatrix report={selectedEntry.report} classNames={classNames} />
        </div>
      )}
    </div>
  );
}
