// TypeScript mirrors of api/schemas.py. Keep in sync with the backend.

export interface ClassificationReportOut {
  confusion_matrix: number[][];
  per_class_precision: Record<string, number>;
  per_class_recall: Record<string, number>;
  per_class_f1: Record<string, number>;
  macro_f1: number;
  balanced_accuracy: number;
  accuracy: number;
  support: Record<string, number>;
}

export interface DatasetMetadataOut {
  feature_columns: string[];
  label_map: Record<string, number>;
  scaler_method: string;
  indicator_params: Record<string, unknown>;
  train_date_range: [string, string];
  val_date_range: [string, string];
  test_date_range: [string, string];
  embargo_bars: number;
  lookback_bars: number;
  forecast_bars: number;
  created_at: string;
}

export interface Candle {
  time: number;
  open: number;
  high: number;
  low: number;
  close: number;
}

export interface LabelMarker {
  time: number;
  label: number;
  label_name: string;
  barrier_touch_bar: number;
}

export interface CandlesResponse {
  symbol: string;
  interval: string;
  count: number;
  start: number | null;
  end: number | null;
  candles: Candle[];
}

export interface LabelsResponse {
  count: number;
  labels: LabelMarker[];
}

export interface ModelReportEntry {
  model_name: string;
  split: string;
  report: ClassificationReportOut;
}

export interface ModelsResponse {
  label_map: Record<string, number>;
  models: ModelReportEntry[];
}

export interface DatasetSummaryResponse {
  metadata: DatasetMetadataOut;
  class_balance: Record<string, number>;
  class_balance_pct: Record<string, number>;
}

export interface ConfigResponse {
  symbol: string;
  interval: string;
  timezone: string;
  lookback_bars: number;
  forecast_bars: number;
  trend_delta: number;
  opposite_delta: number;
  label_map: Record<string, number>;
}

export interface HealthResponse {
  status: string;
  features_file_found: boolean;
  reports_found: string[];
  dataset_metadata_found: boolean;
}
