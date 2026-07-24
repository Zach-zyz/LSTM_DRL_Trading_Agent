import type { ReactNode } from "react";

interface AppLayoutProps {
  chart: ReactNode;
  classBalance: ReactNode;
  modelComparison: ReactNode;
}

export function AppLayout({ chart, classBalance, modelComparison }: AppLayoutProps) {
  return (
    <div
      style={{
        display: "grid",
        gridTemplateColumns: "1fr 340px",
        gridTemplateRows: "1fr auto",
        gap: 16,
        height: "100vh",
        padding: 16,
        boxSizing: "border-box",
        fontFamily: "system-ui, -apple-system, 'Segoe UI', sans-serif",
      }}
    >
      <div style={{ gridColumn: "1 / 2", gridRow: "1 / 3", minHeight: 0, border: "1px solid #e1e0d9", borderRadius: 8, overflow: "hidden" }}>
        {chart}
      </div>
      <div style={{ gridColumn: "2 / 3", gridRow: "1 / 2", border: "1px solid #e1e0d9", borderRadius: 8, padding: 16, overflow: "auto" }}>
        <h3 style={{ marginTop: 0 }}>Class balance</h3>
        {classBalance}
      </div>
      <div style={{ gridColumn: "2 / 3", gridRow: "2 / 3", border: "1px solid #e1e0d9", borderRadius: 8, padding: 16, overflow: "auto" }}>
        <h3 style={{ marginTop: 0 }}>Model comparison (val)</h3>
        {modelComparison}
      </div>
    </div>
  );
}
