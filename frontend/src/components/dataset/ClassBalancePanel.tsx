import { useDatasetSummary } from "../../hooks/useDatasetSummary";
import { LABEL_COLORS } from "../chart/labelColors";

export function ClassBalancePanel() {
  const { data, isLoading, error } = useDatasetSummary();

  if (isLoading) return <p>Loading class balance…</p>;
  if (error) return <p>Failed to load dataset summary: {(error as Error).message}</p>;
  if (!data) return null;

  const entries = Object.entries(data.class_balance_pct).sort((a, b) => b[1] - a[1]);

  return (
    <div>
      <div style={{ display: "flex", height: 24, borderRadius: 4, overflow: "hidden" }}>
        {entries.map(([name, pct]) => (
          <div
            key={name}
            style={{
              width: `${pct}%`,
              background: LABEL_COLORS[name] ?? "#6b7280",
            }}
            title={`${name}: ${pct.toFixed(2)}%`}
          />
        ))}
      </div>
      <ul style={{ listStyle: "none", padding: 0, marginTop: 8, fontSize: 13 }}>
        {entries.map(([name, pct]) => (
          <li key={name} style={{ display: "flex", alignItems: "center", gap: 6, marginBottom: 2 }}>
            <span
              style={{
                display: "inline-block",
                width: 10,
                height: 10,
                borderRadius: 2,
                background: LABEL_COLORS[name] ?? "#6b7280",
              }}
            />
            <span style={{ minWidth: 70 }}>{name}</span>
            <span style={{ fontVariantNumeric: "tabular-nums", color: "#52514e" }}>
              {data.class_balance[name]} ({pct.toFixed(2)}%)
            </span>
          </li>
        ))}
      </ul>
      <p style={{ fontSize: 12, color: "#898781", marginTop: 8 }}>
        {data.metadata.lookback_bars}-bar lookback, {data.metadata.forecast_bars}-bar forecast window
      </p>
    </div>
  );
}
