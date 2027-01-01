from pathlib import Path
from content_factory.calendar_director.config import DirectorConfig, load_config

FIXTURE = """
reddit:
  subreddits: [sourdough, Coffee]
  min_upvotes: 30
  max_age_hours: 72
google_news:
  seed_terms:
    - "sourdough, rye"
    - "fertility"
  region: IN
hard_rejects:
  - blame_others
  - celebrity_gossip
score_boost_keywords:
  india: 0.05
"""

def test_load_config_parses_yaml(tmp_path):
    p = tmp_path / "config.yaml"
    p.write_text(FIXTURE)
    cfg = load_config(p)
    assert isinstance(cfg, DirectorConfig)
    assert cfg.reddit.subreddits == ["sourdough", "Coffee"]
    assert cfg.reddit.min_upvotes == 30
    assert cfg.google_news.seed_terms == ["sourdough, rye", "fertility"]
    assert cfg.google_news.region == "IN"
    assert "blame_others" in cfg.hard_rejects
    assert cfg.score_boost_keywords["india"] == 0.05
