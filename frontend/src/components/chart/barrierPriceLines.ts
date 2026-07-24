import type { ISeriesApi, IPriceLine } from "lightweight-charts";

export function drawBarrierLines(
  series: ISeriesApi<"Candlestick">,
  closePrice: number,
  upTargetDelta: number,
  downStopDelta: number,
): [IPriceLine, IPriceLine] {
  const upper = series.createPriceLine({
    price: closePrice + upTargetDelta,
    color: "#1a7f5a",
    lineWidth: 1,
    lineStyle: 2, // dashed
    axisLabelVisible: true,
    title: `upper (+${upTargetDelta.toFixed(2)})`,
  });
  const lower = series.createPriceLine({
    price: closePrice - downStopDelta,
    color: "#c0392b",
    lineWidth: 1,
    lineStyle: 2,
    axisLabelVisible: true,
    title: `lower (-${downStopDelta.toFixed(2)})`,
  });
  return [upper, lower];
}

export function clearBarrierLines(series: ISeriesApi<"Candlestick">, lines: IPriceLine[]) {
  for (const line of lines) {
    series.removePriceLine(line);
  }
}
