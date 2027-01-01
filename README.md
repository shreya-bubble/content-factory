# Content Factory

Drop ideas in Slack or add them to the calendar. The factory writes the posts and makes the pictures, voiceovers and reels. Anyone on the team approves with a ✅ in Slack, and approved posts are scheduled.

## Set it up

1. Fill in `config/brand.yaml`. Everything that gets written is based on it.
2. Put a picture of your presenter at `assets/presenter.png`. Reels are skipped until you do.
3. Add your own keys to `.env`. Each section says what it is for.
4. Put your documents in `our_data/docs`.
5. Optional: add your team to `config/team.yaml`, and topics and banned phrases to `config/taxonomy.yaml`.

Then install and prepare the database (needs Python 3.11 or newer, Postgres with pgvector, Redis and ffmpeg):

```bash
uv sync
uv run python -m content_factory.brain.migrate
uv run python -m content_factory.ingestion.internal.run_all
```

## Files you will edit

| File | What it controls |
|---|---|
| `config/brand.yaml` | Who you are, your colours, and words the voice should say a certain way |
| `config/channels/` | Style and posting times for each channel |
| `config/taxonomy.yaml` | Topics, banned phrases and claim rules |
| `config/ai_tells.yaml`, `config/voice_rules.yaml` | Writing habits to avoid |
| `content_drafts/CONTENT_CALENDAR_15_DAYS.md` | What to post and when |

## Safety switches

`.env` starts with paid video making off and Instagram posting paused. Turn them on when you have checked the results.

## Tests

```bash
uv run pytest
```
