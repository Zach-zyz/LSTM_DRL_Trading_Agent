import { AppLayout } from "./components/layout/AppLayout";
import { CandlestickChart } from "./components/chart/CandlestickChart";
import { ModelComparisonPanel } from "./components/models/ModelComparisonPanel";
import { ClassBalancePanel } from "./components/dataset/ClassBalancePanel";
import { useHealth } from "./hooks/useHealth";
import { useConfig } from "./hooks/useConfig";
import { useCandles } from "./hooks/useCandles";
import { useLabels } from "./hooks/useLabels";

function App() {
  const { data: health, isLoading: healthLoading } = useHealth();
  const { data: config } = useConfig();
  const { data: candlesData, isLoading: candlesLoading, error: candlesError } = useCandles();
  const { data: labelsData } = useLabels();

  if (healthLoading) {
    return <p style={{ padding: 16 }}>Checking pipeline status…</p>;
  }

  if (health && !health.features_file_found) {
    return (
      <p style={{ padding: 16 }}>
        No feature data found yet — run <code>scripts/run_build_features.py</code> first.
      </p>
    );
  }

  if (candlesLoading || !config) {
    return <p style={{ padding: 16 }}>Loading chart data…</p>;
  }

  if (candlesError) {
    return <p style={{ padding: 16 }}>Failed to load candles: {(candlesError as Error).message}</p>;
  }

  return (
    <AppLayout
      chart={
        <CandlestickChart
          candles={candlesData?.candles ?? []}
          labels={labelsData?.labels ?? []}
          upTargetDelta={config.trend_delta}
          downStopDelta={config.opposite_delta}
        />
      }
      classBalance={<ClassBalancePanel />}
      modelComparison={<ModelComparisonPanel />}
    />
  );
}

export default App;
