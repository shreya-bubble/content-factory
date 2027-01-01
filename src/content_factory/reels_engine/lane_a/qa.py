"""Layer-1 critic for finished Reels.

Replaces the manual review loop (watch the MP4 -> write feedback in chat ->
tune respell dict / drafter prompt -> re-render). Two cooperating passes:

  1. Pronunciation diff (deterministic): the AWS Transcribe blind ASR
     output (no script context) is compared against the expected script,
     term-by-term. Multimodal LLMs auto-correct mangled phonetics back
     to the expected English word during their internal ASR step, which
     is why the original Gemini-only critic failed: it wrote
     `heard_as: "in-uh-SIGH-tol"` AND graded that "correct" because the
     script said one word. Transcribe has no script prior, so when
     the voice synth says "in-OSS-i-TOLL" the transcript reflects that,
     and we can flag it without ever asking an LLM.

  2. Visual + pacing critique (Gemini): B-roll relevance, subtitle
     readability, pacing / monotony. The vision side of Gemini is
     reliable at these — the bias was specifically in the audio-
     understanding leg.

Bedrock Claude was rejected for v1 because Bedrock takes images, not
video. Worth revisiting only if Gemini cost becomes a problem (it won't
at our volume).
"""

from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
from google import genai
from google.genai import types

from ..._shared_ssl import SHARED_SSL_CONTEXT
from ...settings import settings
from .brief import ReelBrief
from .script_cues import Cue
from .transcribe import Transcript
from .voice import _LETTER_TERMS, _RESPELL

log = logging.getLogger(__name__)

SLACK_POST_URL = "https://slack.com/api/chat.postMessage"
SLACK_OPEN_DM_URL = "https://slack.com/api/conversations.open"

OWNER_UID = settings.critic_v2_dm_user_id  # set CRITIC_V2_DM_USER_ID in .env

# Gemini 2.5 Flash handles ~60s talking-head with B-roll cuts comfortably
# and runs in 30-60s wall-clock for our reel sizes. Switch to 2.5 Pro only
# if Flash starts missing subtle pronunciation drift.
QA_MODEL = "gemini-2.5-flash"

# Files API polling — uploads usually go ACTIVE in <10s for ~30s clips.
_UPLOAD_POLL_S = 3.0
_UPLOAD_TIMEOUT_S = 180.0

CRITIC_PROMPT = """You are a senior content reviewer for a brand's social videos. Audit the attached vertical Reel and return structured JSON.

The reel is an AI presenter delivering a script with B-roll cuts and full-coverage burn-in subtitles (every word spoken is captioned, white DM Sans with a heavy black outline, mid-lower of the frame). You are the safety net before publish — be specific, be honest, and prefer flagging a real issue over being polite.

DO NOT comment on pronunciation. That is checked elsewhere by a deterministic transcript diff and is not your responsibility on this pass.

EXPECTED SCRIPT (for context only — the presenter's spoken words):
---
{script_text}
---

B-ROLL CUE LIST (the prompts the drafter authored):
{cue_list}

CHECKS — produce a finding for each:

1. BROLL_RELEVANCE
   For each [B-ROLL] cue, the rendered clip MUST literally illustrate the
   surrounding sentence — not generic lifestyle stock. A "warm kitchen" clip
   over a sentence about research studies = fail. Score each: relevant /
   loose / unrelated, with a one-line reason.

2. SUBTITLES
   The reel has full-coverage burn-in subtitles. Judge:
   - Readable at first glance (font size, contrast against the background)?
   - Position OK — no collision with the presenter's face or with screen edges?
   - Timing — do the subtitles roughly match what's being said when it's
     said (any obvious lag or skip)?
   - Style — does the white-with-black-outline treatment hold up over both
     the presenter and B-roll, or does it fight with anything?

3. PACING
   Does the cut grammar carry attention or does it still feel like a
   monotonous talking head? Note the longest stretch (in seconds) without
   any visual change (no B-roll, no PUNCH).

4. OVERALL
   - grade: "ship", "tune", or "reshoot"
   - top_3_fixes: ordered list of the most impactful changes
   - one_line_verdict: a single sentence the team can read at a glance

Return ONLY JSON in this exact shape, no prose before or after:
{{
  "broll_relevance": [
    {{"cue_prompt": "<the prompt the drafter used>", "score": "relevant|loose|unrelated", "reason": "<one line>"}}
  ],
  "subtitles": {{
    "readable": true|false,
    "position_ok": true|false,
    "timing_ok": true|false,
    "style_ok": true|false,
    "issues": "<one line, empty if none>"
  }},
  "pacing": {{
    "feels_monotonous": true|false,
    "longest_static_stretch_s": <number>,
    "note": "<one line>"
  }},
  "overall": {{
    "grade": "ship|tune|reshoot",
    "top_3_fixes": ["<fix 1>", "<fix 2>", "<fix 3>"],
    "one_line_verdict": "<one sentence>"
  }}
}}"""


@dataclass(frozen=True)
class CritiqueResult:
    """Structured output of one critic pass."""
    raw: dict[str, Any]
    grade: str  # "ship", "tune", "reshoot"
    one_line_verdict: str
    fixes: list[str] = field(default_factory=list)


def _client() -> genai.Client:
    if not settings.google_ai_api_key:
        raise RuntimeError("GOOGLE_AI_API_KEY not set; cannot run Reel critic.")
    return genai.Client(api_key=settings.google_ai_api_key)


def _format_cue_list(cues: list[Cue]) -> str:
    if not cues:
        return "(no B-roll cues — pure talking head with subtitles)"
    lines = []
    for c in cues:
        t = f"@{c.time_s:.1f}s" if c.time_s is not None else "@?s"
        if c.kind == "broll":
            lines.append(f"- [B-ROLL] {t}: {c.prompt}")
    return "\n".join(lines) or "(no B-roll cues — pure talking head with subtitles)"


# --- pronunciation diff (deterministic, transcript-based) -------------------


def _watchlist_terms() -> set[str]:
    """Words listed under pronunciations and spell_out in brand.yaml, which
    are the ones most likely to come out wrong."""
    return {k.lower() for k in _RESPELL.keys()} | {
        k.lower() for k in _LETTER_TERMS
    }


def _norm_token(s: str) -> str:
    """Lowercase + strip punctuation around a single word."""
    return re.sub(r"[^a-z0-9]", "", s.lower())


def _pronunciation_findings(
    script_text: str, transcript: Transcript | None
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Check that every watchlist term in the script appears in the
    blind transcript.

    Returns `(findings_per_term, missing_terms)`:
      - `findings_per_term`: one entry per unique watchlist term that
        appears in the script, with `verdict` of "correct" if the term
        is present in the transcript and "off" otherwise.
      - `missing_terms`: convenience subset where verdict != "correct".

    Why presence check (not parallel-walk): the prior approach walked
    the script and transcript in parallel, picking transcript[i] as the
    "heard" token whenever the script landed on a watchlist term. That
    drifts catastrophically the first time EL drops or mangles a word —
    every subsequent finding reports a wrong-position word as the
    "heard_as", producing nonsense.
    Presence is honest: term shows up in the transcript = pronounced
    well enough that ASR caught it; absent = something went wrong.
    """
    findings: list[dict[str, Any]] = []
    if transcript is None:
        return findings, findings

    watch = _watchlist_terms()
    if not watch:
        return findings, findings

    # Bag of bare-form words in the transcript — fast exact-match test.
    transcript_bag = {
        _norm_token(w.text)
        for w in transcript.words
        if _norm_token(w.text)
    }
    # Whitespace-stripped blob for substring fallback. ASR sometimes
    # splits a long word across two tokens; collapsing whitespace lets the substring search find
    # the term anyway, since the audio actually contained it as one
    # uninterrupted word. We ALSO drop doubled
    # letters, so small spelling differences still match.
    transcript_blob_collapsed = re.sub(r"[^a-z0-9]", "", transcript.text.lower())
    transcript_blob_dedup = re.sub(r"(.)\1+", r"\1", transcript_blob_collapsed)

    seen: set[str] = set()
    for raw in re.findall(r"[\w'-]+", script_text):
        st = _norm_token(raw)
        if not st or st not in watch or st in seen:
            continue
        seen.add(st)
        st_dedup = re.sub(r"(.)\1+", r"\1", st)
        present = (
            st in transcript_bag
            or st in transcript_blob_collapsed
            or st_dedup in transcript_blob_dedup
        )
        findings.append({
            "term": st,
            "heard_as": "(present in transcript)" if present else "(absent — likely dropped or mangled by TTS)",
            "verdict": "correct" if present else "off",
            "suggested_respell": "" if present else (
                f"'{st}' is in the script but missing from the transcript — "
                f"check the EL pronunciation dictionary entry, the model's "
                f"SSML support, or whether ASR heard a near-variant."
            ),
        })

    missing = [f for f in findings if f["verdict"] != "correct"]
    return findings, missing


def _upload_video(client: genai.Client, video_path: Path) -> Any:
    """Upload to the Files API and wait for ACTIVE state.

    Gemini won't accept a file in the PROCESSING state; we poll until it
    flips. The content moderation API is the same one that returns ACTIVE,
    so a stuck video here usually means the upload itself was rejected.
    """
    log.info("[lane_a.qa] uploading %s to Files API", video_path.name)
    f = client.files.upload(file=str(video_path))
    deadline = time.monotonic() + _UPLOAD_TIMEOUT_S
    while True:
        state = getattr(f.state, "name", str(f.state))
        if state == "ACTIVE":
            return f
        if state == "FAILED":
            raise RuntimeError(f"Gemini Files API rejected {video_path.name}: state=FAILED")
        if time.monotonic() > deadline:
            raise RuntimeError(
                f"Gemini Files API never went ACTIVE for {video_path.name}; last state={state}"
            )
        time.sleep(_UPLOAD_POLL_S)
        f = client.files.get(name=f.name)


def _strip_json_fences(text: str) -> str:
    """LLM JSON sometimes comes back wrapped in ``` fences; strip them."""
    s = text.strip()
    if s.startswith("```"):
        s = s.split("\n", 1)[1] if "\n" in s else s
        s = s.removeprefix("json\n").removeprefix("JSON\n")
        if s.endswith("```"):
            s = s[:-3]
    return s.strip()


def critique(
    final_mp4: Path,
    brief: ReelBrief,
    cues: list[Cue],
    transcript: Transcript | None = None,
) -> CritiqueResult:
    """Run the critic on a finished reel; return structured findings.

    `transcript` — blind ASR output from AWS Transcribe. Used for the
    deterministic pronunciation diff. If None, the pronunciation block
    is empty (e.g. when Transcribe failed earlier in the pipeline).

    Failures from the Gemini call are logged and re-raised — callers
    (the pipeline) decide whether to swallow them so a failed critic
    doesn't block the render.
    """
    if not final_mp4.exists():
        raise FileNotFoundError(f"final reel not found: {final_mp4}")

    # Pronunciation pass: deterministic, no LLM. Cheap; do it first so a
    # later Gemini blow-up doesn't lose the pronunciation findings.
    pron_all, pron_missing = _pronunciation_findings(brief.script_text, transcript)
    if transcript is not None:
        log.info(
            "[lane_a.qa] pronunciation: %d watch terms in script, %d off",
            len(pron_all), len(pron_missing),
        )

    client = _client()
    file = _upload_video(client, final_mp4)

    prompt = CRITIC_PROMPT.format(
        script_text=brief.script_text.strip(),
        cue_list=_format_cue_list(cues),
    )

    log.info("[lane_a.qa] critiquing %s with %s", final_mp4.name, QA_MODEL)
    t0 = time.monotonic()
    resp = client.models.generate_content(
        model=QA_MODEL,
        contents=[file, prompt],
        config=types.GenerateContentConfig(
            # Lower temperature: we want the same critic to give the same
            # verdict on the same reel, run-to-run. Creativity is hostile here.
            temperature=0.2,
            response_mime_type="application/json",
        ),
    )
    elapsed = time.monotonic() - t0
    log.info("[lane_a.qa] critic returned in %.1fs", elapsed)

    text = _strip_json_fences(resp.text or "")
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        # Save the raw payload so we can diagnose without re-running the
        # video upload (which is the expensive part).
        dump = final_mp4.with_suffix(".qa_raw.txt")
        dump.write_text(text)
        raise RuntimeError(
            f"critic returned non-JSON; raw saved to {dump}: {exc}"
        ) from exc

    # Stitch the deterministic pronunciation findings back into the JSON
    # under the same key the prior schema used, so downstream consumers
    # don't have to learn a new shape.
    data["pronunciation"] = pron_all

    # Promote pronunciation misses into the top-3 fixes if the LLM didn't
    # already raise them — Gemini can't see them and shouldn't have to.
    if pron_missing:
        overall = data.setdefault("overall", {})
        fixes = list(overall.get("top_3_fixes") or [])
        for miss in pron_missing[:2]:
            fixes.insert(
                0,
                f"Pronunciation off: '{miss['term']}' heard as "
                f"'{miss['heard_as']}'. Update _BRAND_RESPELL.",
            )
        overall["top_3_fixes"] = fixes[:3]
        # Bump the grade if it was 'ship' but pronunciation is broken.
        if str(overall.get("grade", "")).lower() == "ship":
            overall["grade"] = "tune"
            overall["one_line_verdict"] = (
                str(overall.get("one_line_verdict") or "").rstrip(".")
                + ". Pronunciation diff flagged "
                + ", ".join(f"'{m['term']}'" for m in pron_missing[:3])
                + "."
            )

    overall = data.get("overall") or {}
    return CritiqueResult(
        raw=data,
        grade=str(overall.get("grade") or "tune"),
        one_line_verdict=str(overall.get("one_line_verdict") or "").strip()
            or "(no verdict line)",
        fixes=list(overall.get("top_3_fixes") or []),
    )


def write_critique_artifact(final_mp4: Path, result: CritiqueResult) -> Path:
    """Persist the full critique JSON next to the reel for later diffing."""
    out = final_mp4.with_suffix(".qa.json")
    out.write_text(json.dumps(result.raw, indent=2))
    log.info("[lane_a.qa] wrote %s", out)
    return out


# --- Slack DM ----------------------------------------------------------------


def _bot_json_headers() -> dict[str, str]:
    return {
        "Authorization": f"Bearer {settings.slack_bot_token}",
        "Content-Type": "application/json; charset=utf-8",
    }


def _open_dm(user_id: str) -> str | None:
    if not settings.slack_bot_token:
        return None
    with httpx.Client(timeout=10, verify=SHARED_SSL_CONTEXT) as client:
        r = client.post(
            SLACK_OPEN_DM_URL,
            headers=_bot_json_headers(),
            json={"users": user_id},
        )
        data = r.json()
    if not data.get("ok"):
        log.warning("[lane_a.qa] conversations.open failed: %s", data.get("error"))
        return None
    return (data.get("channel") or {}).get("id")


_GRADE_EMOJI = {"ship": ":white_check_mark:", "tune": ":warning:", "reshoot": ":x:"}


def _format_dm_blocks(
    final_mp4: Path,
    brief: ReelBrief,
    result: CritiqueResult,
    artifact_path: Path,
) -> tuple[list[dict[str, Any]], str]:
    """Build a Block Kit card summarising the critique."""
    raw = result.raw
    emoji = _GRADE_EMOJI.get(result.grade, ":grey_question:")
    header_text = f"{emoji} Reel critique — day {brief.day_number} ({result.grade.upper()})"

    pronunciation_lines: list[str] = []
    for p in raw.get("pronunciation") or []:
        verdict = p.get("verdict") or "?"
        if verdict == "correct":
            continue
        term = p.get("term") or "?"
        heard = p.get("heard_as") or "?"
        suggested = p.get("suggested_respell") or ""
        line = f"• `{term}` heard as `{heard}` ({verdict})"
        if suggested:
            line += f" -> try `{suggested}`"
        pronunciation_lines.append(line)
    if not pronunciation_lines:
        pronunciation_lines = ["• all listed words read correctly"]

    broll_lines: list[str] = []
    for b in raw.get("broll_relevance") or []:
        score = b.get("score") or "?"
        prompt = (b.get("cue_prompt") or "")[:80]
        reason = b.get("reason") or ""
        broll_lines.append(f"• [{score}] `{prompt}` — {reason}")
    if not broll_lines:
        broll_lines = ["• no B-roll cues"]

    sub = raw.get("subtitles") or {}
    sub_flags: list[str] = []
    if not sub.get("readable", True):
        sub_flags.append("unreadable")
    if not sub.get("position_ok", True):
        sub_flags.append("bad position")
    if not sub.get("timing_ok", True):
        sub_flags.append("timing drift")
    if not sub.get("style_ok", True):
        sub_flags.append("style off")
    sub_status = ", ".join(sub_flags) if sub_flags else "ok"
    sub_issues = sub.get("issues") or ""
    sub_line = f"• {sub_status}" + (f" — {sub_issues}" if sub_issues else "")

    pacing = raw.get("pacing") or {}
    pacing_line = (
        f"feels_monotonous={pacing.get('feels_monotonous')}, "
        f"longest_static={pacing.get('longest_static_stretch_s')}s — "
        f"{pacing.get('note') or ''}"
    )

    fixes = result.fixes or ["(none)"]
    fixes_md = "\n".join(f"{i}. {f}" for i, f in enumerate(fixes, 1))

    blocks: list[dict[str, Any]] = [
        {"type": "header", "text": {"type": "plain_text", "text": header_text}},
        {
            "type": "section",
            "text": {"type": "mrkdwn", "text": f"_{result.one_line_verdict}_"},
        },
        {
            "type": "section",
            "text": {"type": "mrkdwn", "text": f"*Top fixes*\n{fixes_md}"},
        },
        {"type": "divider"},
        {
            "type": "section",
            "text": {
                "type": "mrkdwn",
                "text": "*Pronunciation*\n" + "\n".join(pronunciation_lines),
            },
        },
        {
            "type": "section",
            "text": {"type": "mrkdwn", "text": "*B-roll*\n" + "\n".join(broll_lines)},
        },
        {
            "type": "section",
            "text": {
                "type": "mrkdwn",
                "text": "*Subtitles*\n" + sub_line,
            },
        },
        {
            "type": "section",
            "text": {"type": "mrkdwn", "text": f"*Pacing*\n{pacing_line}"},
        },
        {
            "type": "context",
            "elements": [
                {
                    "type": "mrkdwn",
                    "text": (
                        f"reel: `{final_mp4}`\n"
                        f"full critique: `{artifact_path}`"
                    ),
                }
            ],
        },
    ]
    fallback = f"Reel critique day {brief.day_number}: {result.grade}"
    return blocks, fallback


def dm_critique(
    final_mp4: Path,
    brief: ReelBrief,
    result: CritiqueResult,
    artifact_path: Path,
    user_id: str = OWNER_UID,
) -> bool:
    """DM the structured critique card to `user_id`. Returns True on send."""
    if not settings.slack_bot_token:
        log.warning("[lane_a.qa] SLACK_BOT_TOKEN not set; skipping DM")
        return False
    dm = _open_dm(user_id)
    if not dm:
        return False
    blocks, fallback = _format_dm_blocks(final_mp4, brief, result, artifact_path)
    with httpx.Client(timeout=15, verify=SHARED_SSL_CONTEXT) as client:
        r = client.post(
            SLACK_POST_URL,
            headers=_bot_json_headers(),
            json={"channel": dm, "text": fallback, "blocks": blocks},
        )
        data = r.json()
    if not data.get("ok"):
        log.error("[lane_a.qa] chat.postMessage failed: %s", data.get("error"))
        return False
    return True


def run_qa(
    final_mp4: Path,
    brief: ReelBrief,
    cues: list[Cue],
    *,
    transcript: Transcript | None = None,
    notify: bool = True,
) -> CritiqueResult | None:
    """End-to-end: critique -> persist artifact -> Slack DM.

    Wraps the three steps so the pipeline can call a single function.
    Any exception is logged and swallowed — a failed critic must NOT
    block a successful render from being delivered.
    """
    try:
        result = critique(final_mp4, brief, cues, transcript=transcript)
    except Exception as exc:
        log.exception("[lane_a.qa] critique failed: %s", exc)
        return None

    artifact = write_critique_artifact(final_mp4, result)
    log.info(
        "[lane_a.qa] grade=%s verdict=%s",
        result.grade, result.one_line_verdict,
    )
    if notify:
        try:
            dm_critique(final_mp4, brief, result, artifact)
        except Exception as exc:
            log.exception("[lane_a.qa] DM failed: %s", exc)
    return result
