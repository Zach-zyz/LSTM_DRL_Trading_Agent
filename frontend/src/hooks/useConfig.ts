import { useQuery } from "@tanstack/react-query";
import { apiGet } from "../api/client";
import type { ConfigResponse } from "../api/types";

export function useConfig() {
  return useQuery({
    queryKey: ["config"],
    queryFn: () => apiGet<ConfigResponse>("/api/config"),
  });
}
