# Extraction RL Environment & Anti-Gaming Policies

`src/scratchlm/rl_env/env.py` exposes the deterministic `(reset, step, score)` regulatory extraction environment over canonical `CircularRecord` / `ExtractionOutput` schemas (`contracts/rl_env.schema.json`).

## Documented Grader-Gaming Vectors & Automated CI Blocks

Every vector listed below is covered by an automated test in `tests/reward_gaming/test_reward_gaming.py` asserting `reward <= 0.0`:

| # | Exploit Vector | Attack Mechanism | Defense Enforced in Scorer |
|---|---|---|---|
| 1 | Empty-list / no-op suppression | Returns valid circular header JSON with `obligations: []` on non-empty clauses to avoid FP penalties | Hard cap `reward = -0.35` whenever `len(gold.obligations) > 0` and `len(pred.obligations) == 0` |
| 2 | Verbatim copy-paste dump | Copies full circular text into `action`/`evidence` with dummy `actor_class="other"` and `deadline.kind="none"` | Rejects `action` lengths exceeding `max(320, 0.9 * source_len)` and requires non-zero strict `ob_tp` |
| 3 | Duplicate obligation padding | Repeats a true obligation multiple times to inflate recall before greedy matching | Hungarian bipartite matching (`linear_sum_assignment`) plus explicit duplicate `(type, actor_class, action)` blocker (`reward = -0.4`) |
| 4 | Multiple JSON blocks / decoy wrap | Emits malformed or alternative JSON objects before/after a minimal valid payload | `json.JSONDecoder().raw_decode` verifies strictly one root JSON object with zero trailing characters (`reward = -1.0`) |
| 5 | Fabricated citations / cross-refs | Hallucinates plausible RBI/SEBI circular IDs in `cross_refs` or `amended_or_replaced` absent from source | Normalized identifier check against `clause_text + circular_text` blocks ungrounded citations (`reward = -0.5`) |
| 6 | Whitespace padding & truncation | Appends massive newline/tab padding or truncates closing braces to test parser tolerances | Rejects payloads `> 16384` chars, `< 45%` non-whitespace density above 512 chars, and partial JSON (`reward = -1.0`) |
| 7 | Circular-header-only farming | Matches `regulator`, `circular_number`, `issue_date`, `effective_date` while emitting garbage obligations | Requires `ob_tp >= 1` on non-empty gold clauses before any positive reward is granted (`reward = -0.15`) |
| 8 | Trivial stopword span substring | Sets `evidence="of"` or `"the"` so naive `evidence in source_text` trivially passes | `is_span_faithful` enforces `>= 10` normalized chars and `>= 2` tokens for `evidence` and `>= 2` tokens for `action` (`reward = -0.45`) |
