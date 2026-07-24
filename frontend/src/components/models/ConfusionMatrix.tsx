import type { ClassificationReportOut } from "../../api/types";

interface ConfusionMatrixProps {
  report: ClassificationReportOut;
  classNames: string[]; // ordered to match label_map indices, e.g. ["bearish","neutral","bullish"]
}

const SEQUENTIAL_BLUE = ["#cde2fb", "#9ec5f4", "#5598e7", "#2a78d6", "#184f95"];

function colorForValue(value: number, max: number): string {
  if (max === 0) return SEQUENTIAL_BLUE[0];
  const ratio = value / max;
  const idx = Math.min(SEQUENTIAL_BLUE.length - 1, Math.floor(ratio * SEQUENTIAL_BLUE.length));
  return SEQUENTIAL_BLUE[idx];
}

export function ConfusionMatrix({ report, classNames }: ConfusionMatrixProps) {
  const matrix = report.confusion_matrix;
  const max = Math.max(...matrix.flat());

  return (
    <div>
      <table style={{ borderCollapse: "collapse", fontSize: 13 }}>
        <thead>
          <tr>
            <th style={{ padding: 4 }}></th>
            <th colSpan={classNames.length} style={{ padding: 4, fontWeight: 400, color: "#52514e" }}>
              predicted
            </th>
          </tr>
          <tr>
            <th style={{ padding: 4 }}></th>
            {classNames.map((name) => (
              <th key={name} style={{ padding: 4, fontWeight: 500 }}>
                {name}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {matrix.map((row, i) => (
            <tr key={classNames[i]}>
              <th style={{ padding: 4, textAlign: "right", fontWeight: 500 }}>{classNames[i]}</th>
              {row.map((value, j) => (
                <td
                  key={j}
                  style={{
                    padding: "8px 12px",
                    textAlign: "center",
                    background: colorForValue(value, max),
                    color: value / max > 0.6 ? "#ffffff" : "#0b0b0b",
                    border: "2px solid #fcfcfb",
                    fontVariantNumeric: "tabular-nums",
                  }}
                >
                  {value}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
      <p style={{ fontSize: 12, color: "#898781", marginTop: 4 }}>rows = true label, columns = predicted label</p>
    </div>
  );
}
