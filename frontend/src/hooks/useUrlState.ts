import { useSearchParams } from 'react-router-dom';

export function useUrlState() {
  const [params, setParams] = useSearchParams();
  const update = (values: Record<string, string | number | null>, replace = false) => setParams((previous) => {
    const next = new URLSearchParams(previous);
    for (const [field, value] of Object.entries(values)) {
      if (value === '' || value === null) next.delete(field);
      else next.set(field, String(value));
    }
    return next;
  }, { replace });
  const page = (key = 'page') => {
    const value = Number(params.get(key));
    return Number.isSafeInteger(value) && value > 0 ? value : 1;
  };
  return { params, update, page };
}
