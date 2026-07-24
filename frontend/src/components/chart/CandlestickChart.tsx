import { useEffect, useRef } from "react";
import { createSeriesMarkers, type ISeriesMarkersPluginApi, type IPriceLine, type Time } from "lightweight-charts";
import { useLightweightChart } from "./useLightweightChart";
import { LABEL_COLORS } from "./labelColors";
import { drawBarrierLines, clearBarrierLines } from "./barrierPriceLines";
import type { Candle, LabelMarker } from "../../api/types";

interface CandlestickChartProps {
  candles: Candle[];
  labels: LabelMarker[];
  upTargetDelta: number;
  downStopDelta: number;
}

export function CandlestickChart({ candles, labels, upTargetDelta, downStopDelta }: CandlestickChartProps) {
  const containerRef = useRef<HTMLDivElement>(null);
  const { chartRef, seriesRef, ready } = useLightweightChart(containerRef);
  const markersPluginRef = useRef<ISeriesMarkersPluginApi<Time> | null>(null);
  const barrierLinesRef = useRef<IPriceLine[]>([]);

  useEffect(() => {
    if (!ready || !seriesRef.current) return;
    seriesRef.current.setData(
      candles.map((c) => ({
        time: c.time as Time,
        open: c.open,
        high: c.high,
        low: c.low,
        close: c.close,
      })),
    );
  }, [ready, candles, seriesRef]);

  useEffect(() => {
    if (!ready || !seriesRef.current) return;

    const markerPosition = (labelName: string): "aboveBar" | "belowBar" | "inBar" => {
      if (labelName === "bearish") return "aboveBar";
      if (labelName === "bullish") return "belowBar";
      return "inBar";
    };

    // bearish -> "S" (Sell), bullish -> "B" (Buy) — avoids both classes reading as "B"
    const markerText = (labelName: string): string => {
      if (labelName === "bearish") return "S";
      if (labelName === "bullish") return "B";
      return "N";
    };

    const markers = labels.map((l) => ({
      time: l.time as Time,
      position: markerPosition(l.label_name),
      color: LABEL_COLORS[l.label_name] ?? "#6b7280",
      shape: "circle" as const,
      text: markerText(l.label_name),
    }));

    if (!markersPluginRef.current) {
      markersPluginRef.current = createSeriesMarkers(seriesRef.current, markers);
    } else {
      markersPluginRef.current.setMarkers(markers);
    }
  }, [ready, labels, seriesRef]);

  useEffect(() => {
    if (!ready || !chartRef.current || !seriesRef.current) return;
    const chart = chartRef.current;
    const series = seriesRef.current;

    const handleClick = (param: { time?: Time }) => {
      if (!param.time) return;
      const clicked = candles.find((c) => c.time === param.time);
      if (!clicked) return;

      clearBarrierLines(series, barrierLinesRef.current);
      barrierLinesRef.current = drawBarrierLines(series, clicked.close, upTargetDelta, downStopDelta);
    };

    chart.subscribeClick(handleClick);
    return () => chart.unsubscribeClick(handleClick);
  }, [ready, candles, upTargetDelta, downStopDelta, chartRef, seriesRef]);

  return <div ref={containerRef} style={{ width: "100%", height: "100%" }} />;
}
