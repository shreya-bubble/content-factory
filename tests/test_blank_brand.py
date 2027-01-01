"""The starter setup must work before anything is filled in, and the AI
instructions must describe the brand in config/brand.yaml and nobody else."""

import json
import re
from datetime import date, time
from types import SimpleNamespace

import pytest
import yaml

from content_factory import brand
from content_factory.calendar_director import scorer
from content_factory.drafting import (
    draft_from_brief,
    draft_linkedin,
    draft_x,
    filters,
    retrieval,
    voice_check,
)
from content_factory.imaging import daily_render, overlay, prompt_builder
from content_factory.ingestion import authorship, classify
from content_factory.planning import (
    calendar_parser,
    regenerate_calendar,
    regenerate_daily_packet,
)
from content_factory.publishing import packet_ingestor
from content_factory.reels_engine import render_for_packet
from content_factory.reels_engine.lane_a import voice
from content_factory.scoring import score

# Words that would mean a prompt describes some other business.
OTHER_BRAND = re.compile(
    r"(?<![a-z_])(women'?s?|wellness|ayurved\w*|doctors?|clinic\w*|supplements?|whatsapp|indian)(?![a-z_])",
    re.IGNORECASE,
)
ATOM = {"id": "a1", "source": "docs", "source_tier": "internal_product", "title": "Rye", "body": "Rye bread"}


@pytest.fixture
def bakery(tmp_path, monkeypatch):
    (tmp_path / "brand.yaml").write_text(
        yaml.safe_dump({"name": "Sunrise Bakery", "about": "Fresh bread", "never_claim": ["We ship abroad"]})
    )
    monkeypatch.setattr(brand, "CONFIG_DIR", tmp_path)


def check(prompt: str) -> None:
    assert "Sunrise Bakery" in prompt
    assert OTHER_BRAND.findall(prompt) == []
    for left in ("{brand}", "{brand_name}"):
        assert left not in prompt


def capture(monkeypatch, module, reply="{}"):
    seen = []

    def fake(*, messages, system="", **_):
        seen.append(system + "\n" + messages[0]["content"])
        return reply

    monkeypatch.setattr(module, "call_messages", fake)
    return seen


def test_blank_brand_file_is_safe():
    assert brand.name()
    assert brand.block().startswith("Brand: ")


def test_linkedin_and_x_prompts(bakery, monkeypatch):
    claims = retrieval.load_banned_claims_block()
    credit = retrieval.build_author_credit_block(ATOM)
    for module, hook, deliver in (
        (draft_linkedin, lambda: draft_linkedin.run_hook_lab(ATOM, "angle", "linkedin_brand", "t", claims), draft_linkedin.run_deliver),
        (draft_x, lambda: draft_x.run_hook_lab_x(ATOM, "angle", "t", claims), draft_x.run_deliver_x),
    ):
        seen = capture(monkeypatch, module)
        hook()
        deliver(ATOM, "angle", "a hook", "", "", claims, "", filters.build_rules_block_for_prompt(), "", credit)
        assert len(seen) == 2
        for prompt in seen:
            check(prompt)
            assert not re.search(r"\{[a-z_]+\}", prompt)


@pytest.mark.parametrize("handle,fmt", [("linkedin_brand", "text"), ("instagram_brand", "carousel"), ("instagram_brand", "reel")])
def test_calendar_prompt(bakery, monkeypatch, handle, fmt):
    monkeypatch.setattr(draft_from_brief, "_fetch_visual_references", lambda **_: [])
    monkeypatch.setattr(draft_from_brief, "find_citations", lambda *a, **k: [])
    seen = []
    monkeypatch.setattr(draft_from_brief, "_call", lambda prompt: seen.append(prompt) or "Our rye takes two days to make.")
    result = draft_from_brief.draft_from_brief(handle=handle, format_key=fmt, template="t", brief="How we bake rye")
    check(seen[0])
    assert "Never claim: We ship abroad" in seen[0]
    assert result.confidence == "high"


def test_reel_script_and_scoring_prompts(bakery, monkeypatch):
    import content_factory.llm as llm

    seen = capture(monkeypatch, llm, "### Script\nhi")
    row = calendar_parser.CalendarRow(date(2027, 1, 4), "Instagram", "instagram", "reel", "How we bake rye", "Ready")
    calendar_parser._normalize(row)
    regenerate_daily_packet._draft_reel_extras(row, caption="Rye day")
    classify_seen = capture(monkeypatch, classify, '{"topics": []}')
    classify.classify_atom("Rye", "Rye bread")
    score_seen = capture(monkeypatch, score)
    score.score_atom(ATOM)
    prompts = seen + classify_seen + score_seen
    assert len(prompts) == 3
    for prompt in prompts:
        check(prompt)
    check(brand.fill(prompt_builder.SYSTEM_PROMPT))
    check(brand.fill(scorer.PROMPT_PATH.read_text()))
    check(regenerate_calendar.REGEN_PROMPT.replace("{brand}", brand.block()))


def test_starter_calendar_is_empty_and_accepts_plain_names(tmp_path):
    starter = calendar_parser.DEFAULT_CALENDAR_PATH.read_text()
    assert calendar_parser.parse_calendar() == []
    filled = tmp_path / "cal.md"
    filled.write_text(
        starter
        + "| Mon Jan 4 | LinkedIn | linkedin | text | Three things we learned | Ready |\n"
        + "| Mon Jan 4 | Instagram | instagram | reel | (18:30 IST) How we bake | Ready |\n"
        + "| Tue Jan 5 | Instagram | instagram | reel | How we bake | Ready |\n"
    )
    rows = calendar_parser.parse_calendar(filled)
    assert [r.handle for r in rows] == ["linkedin_brand", "instagram_brand", "instagram_brand"]
    assert [r.slot_time for r in rows] == [time(10, 30), time(18, 30), time(19, 0)]
    assert all(r.draftable and not r.skip_reason for r in rows)
    for row in rows:
        h2 = regenerate_daily_packet._format_h2(row)
        handle = h2.split("·")[1]
        block = packet_ingestor.ParsedBlock(h2, None, handle.strip(), "", *[None] * (len(packet_ingestor.ParsedBlock.__dataclass_fields__) - 4))
        assert block.channel() == row.handle


def test_author_comes_from_the_team_file(tmp_path, monkeypatch):
    (tmp_path / "team.yaml").write_text(yaml.safe_dump({"team": [{"key": "sam", "display_name": "Sam"}]}))
    (tmp_path / "sources.yaml").write_text("internal: {}\n")
    monkeypatch.setattr(authorship, "CONFIG_DIR", tmp_path)
    monkeypatch.setattr(authorship, "_PRIORITY_CACHE", None)
    assert authorship.resolve_author_from_filename("Sam - prices.docx") == "Sam"
    assert authorship.resolve_author_from_filename("prices.docx") is None


def test_starter_rules_catch_bad_writing():
    assert not voice_check.check("This is great \u2014 really").ok
    hits = {v.rule_name for v in filters.scan_draft("Let's dive in. Moreover, this is a game-changer.")}
    assert {"lets_dive_in", "hype_words"} <= hits
    assert "guaranteed results" in retrieval.load_banned_claims_block()
    json.dumps(brand.load())


def test_bot_id_comes_from_settings_not_the_code():
    import inspect

    from content_factory.approval import mention_poller

    assert 'os.environ.get("SLACK_BOT_USER_ID"' in inspect.getsource(mention_poller)


def test_picture_prompts(bakery):
    for headline in ("Bread worth the wait", "For tired parents", "Why slow is better"):
        prompt = daily_render._build_prompt("", headline, "", "instagram_brand", "")
        check(prompt)
        assert "Fresh bread" in prompt


def test_brand_name_on_pictures(bakery, tmp_path, monkeypatch):
    from PIL import Image, ImageChops

    drawn = []
    original = overlay.ImageDraw.ImageDraw.text
    monkeypatch.setattr(
        overlay.ImageDraw.ImageDraw, "text",
        lambda self, xy, text, *a, **k: drawn.append(text) or original(self, xy, text, *a, **k),
    )
    for style in ("card", "clean"):
        for name in ("Sunrise Bakery", "", "The Very Long Named Bakery And Coffee Company Of The Hills"):
            (tmp_path / "brand.yaml").write_text(yaml.safe_dump({"name": name}))
            drawn.clear()
            src = tmp_path / f"{style}{len(name)}.png"
            Image.new("RGB", (1080, 1350), "gray").save(src)
            out = overlay.compose_overlay(str(src), {"template": "pull_quote", "pull_quote": "Slow bread wins"}, style=style)
            assert out
            assert ImageChops.difference(Image.open(src).convert("RGB"), Image.open(out).convert("RGB")).getbbox()
            assert (name in drawn) if name else ("" not in drawn)


def test_colours_come_from_the_brand_file(tmp_path, monkeypatch):
    monkeypatch.setattr(brand, "CONFIG_DIR", tmp_path)
    (tmp_path / "brand.yaml").write_text(yaml.safe_dump({"colours": {"accent": "#FF8000", "text": "orange"}}))
    assert brand.colour("accent") == (255, 128, 0)
    assert brand.colour("text") == brand.colour("text") != (255, 128, 0)
    (tmp_path / "brand.yaml").write_text("")
    assert brand.colour("card") == (255, 255, 255)


def test_voice_skips_the_word_list_when_empty(monkeypatch):
    monkeypatch.setattr(voice, "_RESPELL", {})
    monkeypatch.setattr(voice, "_LETTER_TERMS", [])
    assert voice._ensure_pron_dict() is None
    monkeypatch.setattr(voice, "_RESPELL", {"Nguyen": "win"})
    monkeypatch.setattr(voice, "_LETTER_TERMS", ["FAQ"])
    assert [(r["string_to_replace"], r["alias"]) for r in voice._build_dict_rules()] == [("Nguyen", "win"), ("FAQ", "F A Q")]


def test_reels_need_a_presenter_picture(tmp_path, monkeypatch):
    block = SimpleNamespace(h2_line="19:00 IST · `@instagram` · reel day 12", script="Hello there.", scene=None)
    picture = tmp_path / "me.png"
    monkeypatch.setattr(brand, "presenter_picture", lambda: picture)

    def run():
        return render_for_packet.render_packet_block(
            block, block_index=1, date_str="2027-01-04", output_root=tmp_path / "out", dry_run=True
        )

    missing = run()
    assert missing.mp4_path is None
    assert "config/brand.yaml" in missing.skipped_reason
    picture.write_bytes(b"x")
    assert run().mp4_path
    assert "day_number=12" in (tmp_path / "out" / "block01_dryrun.txt").read_text()
    assert render_for_packet._infer_day_number("19:00 IST · `@instagram` · reel") == 0
