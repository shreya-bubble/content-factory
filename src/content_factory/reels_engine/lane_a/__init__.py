"""Reel maker: script -> voice (ElevenLabs) -> talking presenter (Hedra) ->
cutaway clips, subtitles and captions -> one finished video.

Run a test video:
    python -m content_factory.reels_engine.lane_a.pipeline --day 1
"""

from .brief import ReelBrief
from .pipeline import run_lane_a

__all__ = ["ReelBrief", "run_lane_a"]
