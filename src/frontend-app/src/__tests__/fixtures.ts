import sample from '../mocks/sample_response.json';
import type { MatchResponse } from '../types';

/** The shipped mock: a clear winner, confidence_score 0.78, level "high". */
export const highConfidence = sample as MatchResponse;

/** Same menu, but the model is torn between the candidates: confidence_score 0.2, level "low". */
export const lowConfidence: MatchResponse = {
  ...highConfidence,
  ranking: highConfidence.ranking.map((r, i) => ({
    ...r,
    p_match: [0.41, 0.38, 0.36][i] ?? r.p_match,
    p_choice: [0.22, 0.2, 0.19][i] ?? r.p_choice,
  })),
  decision: {
    ...highConfidence.decision,
    confidence: 0.22,
    reason: null,
    perplexity: 5,
    confidence_score: 0.2,
    confidence_level: 'low',
    n_candidates: 5,
  },
};

/** The model declined to pick: no winner, abstained. */
export const abstained: MatchResponse = {
  ...lowConfidence,
  decision: {
    ...lowConfidence.decision,
    winner_id: null,
    abstained: true,
    p_none: 0.6,
  },
};
