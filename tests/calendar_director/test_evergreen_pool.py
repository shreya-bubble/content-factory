from content_factory.calendar_director.evergreen_pool import (
    EvergreenPool,
    EvergreenItem,
)


def test_pool_rotates_pillars_on_consecutive_picks():
    pool = EvergreenPool(items=[
        EvergreenItem(pillar="diet", headline="A", cta_keyword="A"),
        EvergreenItem(pillar="skincare", headline="B", cta_keyword="B"),
        EvergreenItem(pillar="diet", headline="C", cta_keyword="C"),
        EvergreenItem(pillar="hair_care", headline="D", cta_keyword="D"),
    ])
    chosen_a = pool.pick_reel(recent_pillars=["diet"])
    assert chosen_a.pillar != "diet"


def test_pool_falls_back_when_only_recent_pillar_available():
    pool = EvergreenPool(items=[
        EvergreenItem(pillar="diet", headline="A", cta_keyword="A"),
    ])
    chosen = pool.pick_reel(recent_pillars=["diet"])
    assert chosen.pillar == "diet"
