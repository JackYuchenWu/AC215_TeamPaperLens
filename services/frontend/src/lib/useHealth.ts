import { useQuery } from '@tanstack/react-query';
import { getHealth } from '../api/client';

/** Polls /health every 2 s until ready, then every minute. */
export function useHealth() {
  return useQuery({
    queryKey: ['health'],
    queryFn: getHealth,
    refetchInterval: (q) => (q.state.data?.state === 'ready' ? 60_000 : 2_000),
    refetchOnWindowFocus: true,
    retry: false,
  });
}
