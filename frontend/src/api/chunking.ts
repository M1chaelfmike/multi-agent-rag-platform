import { api } from './client';

export type Values = Record<string, number>;
export type Fields = Record<string, {
  default: number;
  minimum: number;
  maximum: number;
  unit?: string;
  constraint?: string;
}>;
type Strategy = {
  strategy_id: string;
  display_name: string;
  config_fields: Fields;
};
export type Algorithm = Strategy & {
  strategy_revision: string;
  description: string;
  available: boolean;
  unavailable_reason?: string;
  identity: Record<string, string>;
};
export type Candidate = Strategy & { strategy_rev: string; is_default: boolean };
export type Selection = { strategy_id: string; strategy_revision: string; params: Values };
export type Settings = {
  default_strategy: string;
  strategies: Record<string, { enabled: boolean; params: Values }>;
};
export type Configuration = { revision: number; registry: Algorithm[]; settings: Settings };
type Change<T> = { before: T; after: T };
export type Event = {
  actor: string;
  revision: number;
  changed_at: string;
  restored_from?: number;
  changes: { default_strategy?: Change<string>; strategies?: Change<Settings['strategies']> };
};

const path = '/settings/chunking';
export const chunking = {
  read: (signal: AbortSignal) => api<Configuration>(path, { signal }),
  candidates: (signal: AbortSignal) => api<Candidate[]>('/chunking/strategies', { signal }),
  history: (signal: AbortSignal) => api<Event[]>(path + '/history', { signal }),
  save: (expected_revision: number, settings: Settings) =>
    api<Configuration>(path, { method: 'PUT', body: { expected_revision, settings } }),
  restore: (expected_revision: number, source_revision: number) =>
    api<Configuration>(path + '/restore', { method: 'POST', body: { expected_revision, source_revision } }),
};
