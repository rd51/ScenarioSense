# secrets/

Your real API keys and secrets live **here**, in a file named `.env`, which is **git-ignored and
never committed or shared**.

## Setup

1. From the `prototype/` folder, copy the template into this folder as `.env`:
   ```
   cp .env.example secrets/.env
   ```
2. Open `secrets/.env` and fill in the values. See `../.env.example` for what each key is and
   where to get it.

## What you need (all free unless marked)

| Key | For | Where / cost |
|-----|-----|--------------|
| `FRED_API_KEY` | macro covariates | fred.stlouisfed.org — free, instant |
| `EIA_API_KEY` | oil prices | eia.gov/opendata — free, instant |
| `SEC_CONTACT_EMAIL` | SEC EDGAR access | a real email (SEC terms) — free |
| `LOCAL_LLM_BASE_URL` / `LOCAL_LLM_MODEL` | sensor agents | local open-weight (Ollama/vLLM) — free |
| `DEVILS_ADVOCATE_MODEL` | contrarian agent | a **different** model from the sensors — free if local |
| `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` / `GOOGLE_API_KEY` | optional demo polish | **PAID** — leave blank to stay zero-cost |

GDELT needs no key. The X/social API is **dropped** (paid) — do not add it.

## Rules

- Never commit `secrets/.env` or paste a real key into any other file, doc, or chat.
- The code loads keys from `secrets/.env`; if one is missing it should fail with a clear message
  naming the key. Do not hardcode keys anywhere.
- Rotate any key that is ever exposed.
