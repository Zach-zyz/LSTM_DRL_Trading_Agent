import { useQuery } from "@tanstack/react-query";
import { apiGet } from "../api/client";
import type { LabelsResponse } from "../api/types";

export function useLabels(start?: number, end?: number) {
  return useQuery({
    queryKey: ["labels", start, end],
    queryFn: () => apiGet<LabelsResponse>("/api/labels", { start, end }),
  });
}
