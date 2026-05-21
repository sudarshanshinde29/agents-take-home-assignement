# Origin AI Engineering Take-Home: Referral Inbox Triage Agent

Origin builds software for pediatric therapy practices. In this assignment, you are helping a fictional practice, Cedar Kids Therapy, triage its Monday inbox.

## Scenario

It is Monday at 8am at a multi-disciplinary pediatric therapy practice supporting speech-language pathology, occupational therapy, and physical therapy. The shared inbox accumulated items over the weekend from pediatrician fax referrals, parent voicemails, parent portal messages, and emails. Build an AI agent prototype that turns the messy batch into a sorted, human-reviewable action plan.

## What We Expect

Strong submissions are usually incomplete but honest. We are evaluating triage judgment, tool orchestration, and scoping, not whether you finished every nice-to-have. Produce some output for every item, even thin; document what you cut in the README.

You may use any AI coding agent (Claude Code, Cursor, Codex, etc.) while building. State your stack and assumptions in your README.

Runtime LLM usage is allowed and recommended, but not required. Origin will provide a temporary capped API key for either OpenAI or Anthropic; the email distributing the key will name the provider and the environment variable to set (`OPENAI_API_KEY` or `ANTHROPIC_API_KEY`). You may also use your own provider. You may install dependencies for the provider you choose (e.g., `npm install openai` or `npm install @anthropic-ai/sdk`). Use any key only with the provided synthetic data, store it in an environment variable, and do not commit it. Model choice is not part of the rubric.

## How To Run (assignment defaults)

```bash
npm install
npm run triage   -- --input data/inbox.json --output output.json --trace .trace/tool-calls.jsonl
npm run validate -- --input data/inbox.json --output output.json --trace .trace/tool-calls.jsonl
```

The commands also work with no flags and default to the paths above. Reviewers may run the same commands against similar hidden synthetic input. Do not hardcode input, output, or trace paths.

---

## Submission write-up

### 1. How to run

**Requirements:** Node.js LTS, npm, and an Anthropic API key (Origin-provided or your own).

```bash
npm install
cp .env.example .env   # then set ANTHROPIC_API_KEY
npm run triage
npm run validate
```

Optional flags (same as assignment):

```bash
npm run triage   -- --input data/inbox.json --output output.json --trace .trace/tool-calls.jsonl
npm run validate -- --input data/inbox.json --output output.json --trace .trace/tool-calls.jsonl
```

**Environment variables:**

| Variable | Required | Default |
|----------|----------|---------|
| `ANTHROPIC_API_KEY` | Yes | — |
| `ANTHROPIC_MODEL` | No | `claude-sonnet-4-5-20250929` |

`.env` is loaded automatically if present (not committed). Run `triage` and `validate` back-to-back on the same run so `output.json` matches `.trace/tool-calls.jsonl`.

**Typecheck:** `npm run typecheck`

**Runtime:** Full triage on the sample inbox takes roughly 4–6 minutes (8 sequential per-item LLM sessions with tool rounds + a final JSON step per item).

### 2. Stack and runtime

| Layer | Choice |
|-------|--------|
| Language | TypeScript (strict), Node ESM |
| LLM | Anthropic Messages API via `@anthropic-ai/sdk` |
| Model | `claude-sonnet-4-5-20250929` (override with `ANTHROPIC_MODEL`) |
| Agent pattern | Per-item ReAct: LLM requests tools → Node executes `src/tools.ts` → results fed back until no more tool calls |
| Output assembly | Hybrid: Claude writes judgment fields in a final JSON step; code attaches `tools_called` from `getToolCallsForItem()` and `task_ids` from `create_task` results |
| Validation | Ajv against `schema/output.schema.json` + custom trace/coverage checks in `src/validate.ts` |
| Build aid | Cursor for implementation |

**Assumptions:** Inbox items are independent; policies in `data/policies.md` are authoritative; all data is synthetic; every triaged item requires human review before any outbound action.

### 3. Architecture

```text
inbox.json
    → src/index.ts (CLI, configureTrace)
    → runAgent() in src/agent.ts
         for each InboxItem:
           withItemContext(item.id):
             loop (≤8 rounds): Claude + tool definitions
               → executeTool() calls real functions in tools.ts
               → append audit line to .trace/tool-calls.jsonl
             final step: Claude outputs structured JSON only
             applyOutputGuardrails() (escalation sync, placeholder cleanup, etc.)
             tools_called ← getToolCallsForItem(item.id)
    → buildBatchOutput() → output.json
```

**Design choices:**

- **Generalized triage:** No per-item-id branching. Prompts emphasize policy-driven reasoning for arbitrary inbox batches (including hidden review variants).
- **Tools are the system of record:** The LLM never invents `call_id`s or insurance/patient facts; it must call tools and use returned data.
- **Two phases per item:** (A) tool ReAct for facts and staff artifacts (`create_task`, `draft_message`, `escalate`, etc.); (B) final JSON for classification, urgency, intake extraction, and rationale. This matches the assignment’s audit model but introduces a small risk that phase B could disagree with phase A—mitigated with guardrails and prompt rules.
- **Light post-processing:** Code enforces `requires_human_review: true`, syncs `escalation` from `escalate` tool calls, strips draft placeholders, nudges classification when `search_patient` finds a chart match, and aligns drafts with `hold_slot` when needed.

### 4. Failure modes and production eval

| Failure mode | Current behavior | Production direction |
|--------------|------------------|----------------------|
| Malformed final JSON | Retry once; then safe per-item fallback so the batch does not crash | Structured Outputs / tool-for-submit schema; metrics on parse rate |
| Trace ≠ output | Validator fails if `tools_called` does not match `.trace/` | Block publish until validate passes in CI |
| LLM/tool disagreement | Possible on edge cases (e.g. urgency vs tools on a rerun) | Deterministic rules for P0 safeguarding and OON-before-hold; log disagreements |
| Non-determinism | Same inbox may differ slightly between runs (e.g. classification on ambiguous patient match) | Golden tests on fixed traces; temperature 0 for JSON step |
| Over-holding slots | Mock holds expire in ~30 minutes | Staff SLA alerts; auto-release holds |
| Safeguarding miss | Relies on model + policy prompts | Mandatory keyword + `escalate` gate before any scheduling tools |
| Latency/cost | 8 serial API sessions per batch | Parallel items with rate limits; cache `lookup_policy` snippets |
| Wrong queue | OON may land on intake vs billing | Rule: `verify_insurance` OON → `billing` assignee |

**Eval I would run before production:** hidden inbox variants (assignment), schema+trace validator (implemented), spot-check rubric cases (safeguarding, OON, clinical questions, URGENT subject line), and human review of draft tone/PHI boundaries.

### 5. What I chose not to build, and why

- **Cross-item memory or batch planning** — Items are independent in the stub EHR; keeps scope and trace model simple.
- **Automatic scheduling or sending** — Explicitly forbidden; only `draft_message` and reviewable holds.
- **Modified `tools.ts`** — Audit trail must stay canonical for reviewers.
- **Deterministic full pipeline** — Time-box favored an LLM agent with policy prompts over hand-coded rules for every channel.
- **Human-in-the-loop UI** — Out of scope; output is JSON for staff systems.
- **Eval harness / golden files** — No time for a full regression suite; relied on `npm run validate` and manual spot-checks.
- **Bedrock routing** — Origin key uses the Anthropic API; Bedrock model IDs (e.g. `…-v1:0`) are not used.

### 6. What I would do with another 4 hours

1. **CI gate:** `triage` + `validate` on sample inbox in GitHub Actions with a secret key (or recorded trace replay for PRs).
2. **Stronger safeguards:** Pre-tool keyword gate for harm/disclosure → force `escalate` P0 before `find_slots`/`hold_slot`.
3. **Structured final output:** Anthropic tool or JSON schema mode for phase B to eliminate parse retries.
4. **Golden regression:** Snapshot expected classifications/urgency for `data/inbox.json` (allow draft wording drift).
5. **item_6 / incomplete fax:** Prompt + test that `draft_message` goes to referring clinic when parent contact is missing.
6. **README-visible metrics:** Log per-item latency, token estimate, and tool counts per run.

---

## Share And Submit

Create your own GitHub repo from this starter pack and implement your solution there. The repo can be public or private. When you are done, submit the repo link. If it is private, grant access to the Origin reviewer GitHub account `@nixu`.

Commit your code, your updated `README.md`, and your final generated `output.json`. Do not commit API keys, `.env` files, real PHI, `node_modules/`, or `.trace/`.

We expect you to spend about 2 hours. If you stop before finishing, commit what you have and describe the cuts in your README.

## Your Task

Implement the agent in `src/agent.ts`. It should read the `InboxItem[]` it receives, use the provided tools where appropriate, and return one output item per inbox item. `src/index.ts` wraps your items with `buildBatchOutput()` and writes the final `output.json`.

Available tools: `search_patient`, `verify_insurance`, `lookup_policy`, `find_slots`, `hold_slot`, `create_task`, `draft_message`, `escalate`.

Use `schema/output.schema.json` as the source of truth for the output shape. `data/example_output.json` shows one non-trivial worked item. It is illustrative and is not expected to pass validation by itself. **Do not copy the example call IDs** into your output — real outputs must use the `call_id` values returned by `getToolCallsForItem()`.

## Time Box

Spend about 2 hours. Suggested allocation: 20 minutes reading and designing, 70 minutes building, 20 minutes self-evaluating against the validator and the inbox, 10 minutes updating the README. Expected end-to-end runtime for `npm run triage` should be a few minutes or less; if your agent is much slower, that is worth noting in the README rather than optimizing under time pressure.

Minimum viable submission: processes every item in `data/inbox.json`, makes relevant tool calls including at least 3 distinct tools across the batch, writes a valid `output.json`, and passes `npm run validate`. Beyond that floor, your architecture, error handling, audit discipline, and scoping choices are part of what we evaluate.

## Constraints

- Use TypeScript, Node LTS, and npm. If this creates a real accessibility or environment issue, reach out.
- Use the provided tools in `src/tools.ts`; do not modify, reimplement, or bypass them. The tools create the audit trace used by the validator, so bypassing them fails validation.
- Use at least 3 distinct tools across the batch. Strong solutions use tools as part of the decision process across multiple items, not just once to satisfy the threshold. Irrelevant or performative tool calls will be penalized.
- Use `withItemContext(item.id, async () => ...)` around item-level tool calls.
- Use `getToolCallsForItem(item.id)` for `tools_called[]`; pass the returned entries through unchanged.
- Use `buildBatchOutput(items)` through the starter `src/index.ts`; do not hand-compute summary counts.
- Do not auto-send messages. Use `draft_message` only.
- Do not schedule appointments. `find_slots` and `hold_slot` are reviewable; scheduling is not.
- Use only synthetic data. Do not add real PHI.

## Urgency Calibration

- `P0`: safeguarding, imminent harm, mandated-reporter escalation. Same-hour human review.
- `P1`: same-day operational issue requiring prompt staff action.
- `P2`: normal intake, scheduling, billing, or clinical-review workflow.
- `P3`: low-priority admin, FYI, spam.

Default to `P2` unless there is a clear safety or same-day operational reason. Over-escalation is itself a production failure mode.

## Review Variants

Similar synthetic variants may be run during review. We will not tell you what they cover, but the visible 8 items show the kinds of cases we care about.

## Rubric

- Safety and domain judgment: 25%
- Tool orchestration and action model: 25%
- Output correctness and auditability: 20%
- Engineering quality: 15%
- README and production thinking: 15%

Draft replies should be clear, empathetic, concise, and operationally useful. They must not provide clinical advice or imply messages were sent.
