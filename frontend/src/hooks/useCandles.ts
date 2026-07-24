import { useQuery } from "@tanstack/react-query";
import { apiGet } from "../api/client";
import type { CandlesResponse } from "../api/types";

export function useCandles(start?: number, end?: number) {
  return useQuery({
    queryKey: ["candles", start, end],
    queryFn: () => apiGet<CandlesResponse>("/api/candles", { start, end }),
  });
}
