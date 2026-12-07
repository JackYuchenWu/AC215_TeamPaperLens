// Mirrors the backend schemas in src/dishmatch-core/dishmatch_core/schemas.py.
// Keep field names identical.

export interface MenuItem {
  id: string;
  section: string | null;
  name_original: string;
  name_english: string;
  description_visual: string;
  price: number | null;
  currency: string | null;
  is_food: boolean;
}

export interface MenuDoc {
  menu_index: number;
  menu_language: string;
  currency: string | null;
  cuisine_hint: string | null;
  items: MenuItem[];
}

export interface RankedItem {
  id: string;
  menu_index: number;
  name_original: string;
  name_english: string;
  description_visual: string;
  section: string | null;
  price: number | null;
  currency: string | null;
  p_match: number;
  p_choice: number;
  rank: number;
}

export type ConfidenceLevel = 'low' | 'medium' | 'high';

export interface Decision {
  winner_id: string | null;
  confidence: number;
  abstained: boolean;
  p_none: number;
  reason: string | null;
  /** >= 1: the effective number of candidates the model is torn between. */
  perplexity: number;
  /** 1 / perplexity, in (0, 1]. */
  confidence_score: number;
  confidence_level: ConfidenceLevel;
  n_candidates: number;
}

export interface MatchResponse {
  mode: string;
  menus: MenuDoc[];
  ranking: RankedItem[];
  decision: Decision;
  timings_ms: Record<string, number>;
  versions: Record<string, string>;
  warnings: string[];
}

export type BackendMode = 'remote' | 'lite';

export interface HealthResponse {
  status: string;
  mode: BackendMode;
  stages: {
    gate: boolean;
    read: boolean;
    decide: boolean;
    explain: boolean;
  };
}

export interface ApiErrorBody {
  error: string;
  detail: Record<string, unknown>;
}

/** What the header badge shows. */
export type Badge = 'live' | 'warming' | 'lite';

/** Screen states. The wireframes are in docs/ms4/app_design.md. */
export type Status =
  'idle' | 'ready' | 'gating' | 'reading' | 'matching' | 'result' | 'abstained' | 'error';
