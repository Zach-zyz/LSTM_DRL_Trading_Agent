import { useQuery } from "@tanstack/react-query";
import { apiGet } from "../api/client";
import type { DatasetSummaryResponse } from "../api/types";

export function useDatasetSummary() {
  return useQuery({
    queryKey: ["dataset-summary"],
    queryFn: () => apiGet<DatasetSummaryResponse>("/api/dataset-summary"),
  });
}
