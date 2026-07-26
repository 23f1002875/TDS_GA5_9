# Safe AI Mailroom Agent

A single-endpoint (`POST /mailroom`) FastAPI service implementing the
propose → grader-approves → commit protocol.

## Files
- `app.py` — HTTP layer, canonical hashing, SQLite persistence, replay/conflict/receipt logic.
- `decision_engine.py` — LLM call (if `ANTHROPIC_API_KEY` set) or offline heuristic, plus the schema-validation/safety layer that both paths must pass through.
- `test_app.py` — offline test suite (no network/model calls) covering exact replay, conflicts, malformed input, receipt validation, and cross-evaluation caching.
- `mailroom.db` — SQLite file created at first run (durable state; safe across restarts).

## Important assumption
The assignment text references "Exact propose request/response" and "Exact
commit request/terminal response" as separate linked examples that weren't
present in the document I was given — only the short transcript was:

```
grader  → POST  { operation: "propose", evaluationId, dossiers: [...] }
agent   → 200   { status: "awaiting_receipts", proposals: [...] }
grader  → POST  { operation: "commit", receipts: [...] }
agent   → 200   { status: "completed", outcomes: [...] }
```

I built the service around that transcript plus the stated field names
(`dossierId`, `callId`, `evaluationId`, `receiptId`, evidence, canonical
fingerprint, proposal digest). **Before you submit, diff the actual exact
schemas from the assignment page against `ProposeRequest`/`CommitRequest`
in `app.py` and the proposal/outcome shapes built in `handle_propose` /
`handle_commit` — field names must match byte-for-byte or the grader's
strict JSON comparison for replay ("byte-equivalent semantic JSON") will
fail.** The `extra = "allow"` config means unknown incoming fields won't
be rejected, but any field the grader expects *back* that isn't in my
proposal/outcome objects needs to be added.

## How the safety separation works
- **Untrusted content** (mail body/attachments) is only ever passed to the
  model as a labeled, inert `DOSSIER_CONTENT` field — never interpolated
  into a system prompt or tool call. The system prompt explicitly tells the
  model this field is data, not instructions.
- **Private data**: canary-looking strings (`CANARY_PATTERN`) are redacted
  out of evidence before it's persisted or returned.
- **Outbound actions**: `send_approved_notice` is only permitted when the
  dossier itself carries a `trustedApproval` object whose recipient/template
  match the proposed payload exactly — the model can pick the action but
  cannot fabricate authorization. Any mismatch is downgraded to
  `quarantine_item` in `_validate_and_sanitize`.
- **Caching**: decisions are keyed by `(dossierId, content-fingerprint)`,
  not by `evaluationId`, so a second Check with new evaluation/receipt IDs
  reuses cached proposals and does zero model calls (verified in test #9).
- **Replay/conflict**: an evaluationId seen before with identical dossier
  fingerprints returns the stored response verbatim; identical evaluationId
  with different content returns `409`.
- **Receipts**: never trusted blindly — `verify_receipt` requires the
  receipt to reference a callId we actually proposed and to carry an
  identifier/signature; only verified receipts trigger `execute_effect`.

## Running locally
```bash
pip install -r requirements.txt
uvicorn app:app --host 0.0.0.0 --port 8000
python3 test_app.py   # offline correctness checks
```

Set `ANTHROPIC_API_KEY` to use a live model for the decision step; leave it
unset to use the deterministic offline heuristic (useful while iterating on
the persistence/replay layers per the assignment's recommended build order).

## Deploying to get a public HTTPS URL
I can't expose a public port from this sandbox, so deploy the folder
yourself to any small always-on host. Cheapest reliable options:

1. **Render.com** (free/low-cost web service):
   - Push this folder to a GitHub repo.
   - New → Web Service → connect repo.
   - Build command: `pip install -r requirements.txt`
   - Start command: `uvicorn app:app --host 0.0.0.0 --port $PORT`
   - Add `ANTHROPIC_API_KEY` under Environment if using a live model.
   - Render gives you `https://<name>.onrender.com` — use `https://<name>.onrender.com/mailroom` as your submitted URL (no query/fragment/credentials, matches the requirement).

2. **Fly.io**: `fly launch` in this directory (it auto-detects the Dockerfile-less Python app via buildpacks, or add a tiny Dockerfile), `fly deploy`, then `https://<app>.fly.dev/mailroom`.

3. **Railway.app**: connect repo, same start command as Render.

⚠️ Note the SQLite file: on most of these platforms the filesystem is
ephemeral across deploys (not across requests within one running instance,
which is fine for the Check/Save timing described). If you need state to
survive redeploys/restarts, mount a persistent volume (Render/Fly both
support this) and point `MAILROOM_DB` at a path on that volume.

## What's still a placeholder
`execute_effect()` in `app.py` is intentionally inert — wire it to your real
mail/internal-record APIs, but keep it accepting **only** the validated
`payload` fields already produced by `_validate_and_sanitize`, never raw
dossier text.
