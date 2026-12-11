# Twitter Bookmark RAG + Knowledge Graph + Offer Verifier

Compact, \$0-cost pipeline that syncs your X/Twitter bookmarks every 10 minutes into a cloud **Neon Postgres + `pgvector` + Knowledge Graph** database, classifies offers + KG triples in **1 batched Groq call**, verifies live offer pages with a **two-stage HTTP + Playwright inspector**, and alerts/reminds you on **Telegram** (phone, tablet, PC).

## Architecture Highlights
- **4-Signal Reciprocal Rank Fusion (RRF) Search** in one Neon Postgres query: BM25-style FTS (`ts_rank_cd`) + `pg_trgm` fuzzy/typo matching + 1-hop Knowledge Graph traversal (`kg_entities`/`kg_edges`) + `pgvector` cosine similarity.
- **Groq Dual-Model + Prompt Caching**: `openai/gpt-oss-20b` (`reasoning_effort="low"`, batch of 10 in 1 call) for extraction & page checks; `openai/gpt-oss-120b` for RAG Q&A & digests, with automatic `429` fallback.
- **Two-Stage Offer-Page Inspector** (`browser_inspector.py`): ~150ms `httpx` pre-check first, falling back to a persistent Chromium profile (where you sign into your secondary Google account once) with image/font/CSS blocking for ~5x faster loads. Automatically marks dead offers `expired` and flags login/CAPTCHA gates cleanly.

## Files
- `config.py` — `.env` loader
- `db.py` — Neon Postgres 4-signal RRF hybrid search, KG storage/queries, task & live-status tracking
- `ai_engine.py` — Batched freebie + KG triple extraction, offer-page verification, RAG Q&A, reminder digest
- `browser_inspector.py` — Two-stage HTTP + Playwright offer-page verifier & `--login` for secondary Google profile
- `sync_bookmarks.py` — 10-minute bookmark sync via `twifork` (`cookies.json`) + live page checks + Telegram alerts
- `bot.py` — Telegram bot (`/todo`, `/graph <topic>`, `/remind`, `/sync`, `/stats`, plus free-form RAG chat)
- `setup_scheduler.ps1` — Registers 10-minute sync + 9 AM daily digest in Windows Task Scheduler

## 24/7 Cloud Deployment (\$0, Never Sleeps, PC Can Stay Off)

### A. Cloud Auto-Sync (Private GitHub Actions Cron)
1. Push this folder to a **private GitHub repository** (`.env` and `cookies.json` are gitignored).
2. In GitHub: **Settings → Secrets and variables → Actions → New repository secret**, add:
   - `DATABASE_URL` (from your `.env`)
   - `LLM_API_KEY` (your Groq key)
   - `TELEGRAM_BOT_TOKEN` (from `@BotFather`)
   - `TELEGRAM_CHAT_ID` (returned when you send `/start` to your bot)
   - `COOKIES_JSON` (paste the entire contents of your `cookies.json`)
3. Done! [`.github/workflows/sync.yml`](.github/workflows/sync.yml) automatically syncs every 15 minutes (editable to 10 min) and sends a daily 9:00 AM IST digest. You can also trigger `sync` / `backfill` / `digest` manually from the **Actions** tab.

### B. 24/7 Zero-Sleep Telegram Bot (Vercel Free Tier)
1. Import the same private GitHub repo into **Vercel** (Free Hobby plan).
2. In Vercel **Project Settings → Environment Variables**, add:
   - `DATABASE_URL`, `LLM_API_KEY`, `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`
   - *(Optional)* `TELEGRAM_WEBHOOK_SECRET` (any random string), plus `GITHUB_REPO` (`username/repo`) & `GITHUB_PAT` (fine-grained token with Actions write) to enable `/sync` from Telegram.
3. Deploy, then run once from your PC to link Telegram to your Vercel URL:
   ```powershell
   python set_webhook.py https://your-project.vercel.app
   ```

## Local Setup (Optional)

### 1. Export X/Twitter session cookies
Log into `https://x.com` -> install **Cookie-Editor** extension -> **Export -> JSON** -> save as `cookies.json` in this folder.

### 2. Optional: Sign into your secondary Google account for the Offer-Page Inspector
```powershell
pip install playwright
playwright install chromium
python browser_inspector.py --login
```
Sign into your secondary Google account once and close the window; the session stays in `browser_profile/`.

### 3. Add Telegram Bot Token & Start
1. Message `@BotFather` -> `/newbot` -> paste token into `TELEGRAM_BOT_TOKEN=` in `.env`.
2. Run `python bot.py`, send `/start` to your bot, paste the returned Chat ID into `TELEGRAM_CHAT_ID=` in `.env`, and restart `python bot.py`.

### 4. Backfill & Enable 10-Minute Auto-Sync
```powershell
python sync_bookmarks.py --backfill 5 --no-notify
powershell -ExecutionPolicy Bypass -File .\setup_scheduler.ps1
```
