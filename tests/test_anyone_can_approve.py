"""Every post waits for one ✅ on its Slack card, and anyone can give it."""

import pytest

from content_factory.publishing import daily_packet_runner as runner
from content_factory.publishing import packet_signoff_poller as poller
from content_factory.publishing import packet_state

BOT = "UBOT"
PACKET = """# Packet

## 09:00 IST · `@instagram` · feed carousel (rest day)
**Status:** drafted

### Caption
```
Rest is part of the plan.
```
"""


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(packet_state, "STATE_ROOT", tmp_path / "state")
    monkeypatch.setattr(poller.settings, "instagram_publish_paused", False)


def packet(slack_ts="1.0"):
    state = packet_state.PacketState(
        date="2027-01-05", block_index=0, channel="instagram_brand", h2_line="x",
        scheduled_at_iso="2027-01-05T09:00:00+05:30", body="Hi", slack_ts=slack_ts,
    )
    state.save()
    return state


def check(monkeypatch, state, reactions=None, reply=True):
    """Run the poller against a fake Slack card. Returns the posts it scheduled."""
    card = {"ts": "1.0", "user": BOT, "reactions": reactions or []}
    monkeypatch.setattr(poller, "fetch_thread_messages", lambda *_: [card] if reply else [])
    sent = []
    monkeypatch.setattr(poller, "_push_to_postiz", lambda s, *_: sent.append(s))
    poller.process_packet(state, "C1", router=None)
    return sent


def tick(*users, name="white_check_mark"):
    return [{"name": name, "users": list(users)}]


def test_a_tick_from_anyone_schedules_the_post(monkeypatch):
    state = packet()
    assert check(monkeypatch, state, tick("UANYBODY")) == [state]
    assert state.status == "signed_off"


@pytest.mark.parametrize(
    ("reactions", "reply", "slack_ts"),
    [
        ([], True, "1.0"),  # nobody has answered yet
        (tick("U1", name="eyes"), True, "1.0"),  # not an approval
        (tick(BOT), True, "1.0"),  # the bot can't approve its own card
        (tick("U1"), False, "1.0"),  # Slack didn't answer
        (tick("U1"), True, None),  # the card was never posted
    ],
)
def test_without_an_approval_nothing_is_scheduled(monkeypatch, reactions, reply, slack_ts):
    state = packet(slack_ts)
    assert check(monkeypatch, state, reactions, reply) == []
    assert state.status == "drafted"


@pytest.mark.parametrize("card_ts", ["5.0", None])
def test_the_daily_run_posts_one_card_per_post(tmp_path, monkeypatch, card_ts):
    folder = tmp_path / "content_drafts" / "daily_packets"
    folder.mkdir(parents=True)
    (folder / "2027-01-05.md").write_text(PACKET)
    monkeypatch.setattr(runner, "__file__", str(tmp_path / "src/pkg/publishing/runner.py"))
    monkeypatch.setattr(runner, "render_date", lambda _: [])
    cards = []
    monkeypatch.setattr(runner, "post_packet_card", lambda s, _: cards.append(s) or card_ts)

    runner.run_for_date("2027-01-05")
    runner.run_for_date("2027-01-05")

    (state,) = packet_state.list_for_date("2027-01-05")
    assert (state.status, state.slack_ts) == ("drafted", card_ts)
    assert len(cards) == (1 if card_ts else 2), "a failed card is tried again"
