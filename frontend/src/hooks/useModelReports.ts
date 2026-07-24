import { useQuery } from "@tanstack/react-query";
import { apiGet } from "../api/client";
import type { ModelsResponse } from "../api/types";

export function useModelReports() {
  return useQuery({
    queryKey: ["models"],
    queryFn: () => apiGet<ModelsResponse>("/api/models"),
  });
}
