"""Per-date image renderer for daily packets.

For a given packet date, this renders the images each block needs and saves
them under `generated_images/daily_packets/<date>/`. The packet ingestor's
PostSpec then attaches these paths as MediaAssets at schedule time.

Design choices worth knowing:

* **Render at T-24h, not in batch.** The CLI takes one date at a time on
  purpose. Running it daily gives us a feedback loop: tomorrow's render can
  be informed by what is working in today's. The actual "what is working"
  signal isn't wired yet (Postiz analytics + IG insights pull comes later);
  for now `_recent_perf_hint()` returns an empty hint and is a stub for that
  signal to land into.

* **Carousels render slide-by-slide.** Each slide gets its own image (the
  overlay system was designed for one quote per image, not multi-slide
  composites). PostizProvider's IG carousel payload picks the slides up in
  order from the saved files.

* **Reels + Stories don't render here.** Those are video-first. The packet
  flags the source clip; the video pipeline (avatar
  bake-off / ffmpeg overlay) lives elsewhere.

* **Failures are non-fatal.** A single block failing to render does not stop
  the rest of the day. The renderer logs and keeps going.
"""

from __future__ import annotations

import argparse
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path

from .. import brand
from ..publishing.packet_ingestor import (
    ParsedBlock,
    iter_posts_for_date,
)
from ..settings import settings
from . import overlay

# Env flag — set REELS_DRY_RUN=1 to validate the wiring without burning
# ElevenLabs/Hedra credits. Smoke tests + CI use this; production is unset.
_REELS_DRY_RUN = bool(int(os.environ.get("REELS_DRY_RUN", "0") or "0"))


# Channels we render images for. IG Reels + Stories are video-first; skip.
_RENDER_CHANNELS = {
    "linkedin_brand",
    "linkedin_personal",
    "instagram_brand",
}

# Format labels (as written in packet H2 headers) that imply VIDEO output.
# These route to the avatar pipeline via `reels_engine.render_for_packet`
# instead of the image renderer. Stories are filtered separately above.
_VIDEO_FORMAT_TOKENS = ("reel", "video")

# Format labels that imply a multi-slide carousel.
_CAROUSEL_FORMAT_TOKENS = ("carousel", "pdf carousel", "pdf_carousel")


@dataclass
class RenderedAsset:
    block_index: int
    block_h2: str
    image_paths: list[str]  # one per slide for carousels; one element for single-image
    skipped_reason: str | None = None


def render_date(
    date_str: str,
    *,
    out_root: Path | None = None,
    backend: str | None = None,
    overlay_style: str = overlay.STYLE_CARD,
) -> list[RenderedAsset]:
    """Render every renderable block in the packet for `date_str`.

    Returns a list of RenderedAsset (one per block, in packet order).
    """
    out_root = out_root or (Path(settings.generated_images_path) / "daily_packets")
    out_dir = out_root / date_str
    out_dir.mkdir(parents=True, exist_ok=True)

    backend = backend or settings.image_backend
    perf_hint = _recent_perf_hint(date_str)  # stub, returns "" today

    results: list[RenderedAsset] = []
    for idx, (block, _spec) in enumerate(iter_posts_for_date(date_str)):
        result = _render_block(
            idx, block, out_dir, backend=backend, perf_hint=perf_hint,
            overlay_style=overlay_style,
        )
        results.append(result)
    return results


def _render_block(
    idx: int,
    block: ParsedBlock,
    out_dir: Path,
    *,
    backend: str,
    perf_hint: str,
    overlay_style: str,
) -> RenderedAsset:
    """Render one block. Returns a RenderedAsset (possibly with skipped_reason).

    Video blocks (Reels, Daily series, derivatives) are routed to the Lane A
    avatar pipeline via `reels_engine.render_for_packet`. Stories are still
    skipped — they're image+text overlays on shoot footage, no auto-render.
    """
    channel = block.channel()
    if channel not in _RENDER_CHANNELS:
        return RenderedAsset(idx, block.h2_line, [], skipped_reason="non-renderable channel")

    fmt_lower = (block.format_label or "").lower()
    if "stor" in fmt_lower:
        return RenderedAsset(idx, block.h2_line, [], skipped_reason="story block — manual render")
    if any(tok in fmt_lower for tok in _VIDEO_FORMAT_TOKENS):
        return _render_reel(idx, block, out_dir)

    is_carousel = any(tok in fmt_lower for tok in _CAROUSEL_FORMAT_TOKENS)

    try:
        if is_carousel:
            paths = _render_carousel(idx, block, channel, out_dir, backend, perf_hint, overlay_style)
        else:
            paths = _render_single(idx, block, channel, out_dir, backend, perf_hint, overlay_style)
    except Exception as exc:
        print(f"  [render] block {idx} ({block.h2_line[:60]}) failed: {exc}")
        return RenderedAsset(idx, block.h2_line, [], skipped_reason=f"render error: {exc}")

    return RenderedAsset(idx, block.h2_line, paths)


def _render_reel(idx: int, block: ParsedBlock, out_dir: Path) -> RenderedAsset:
    """Route a video block through the Lane A avatar pipeline.

    `out_dir` is `<root>/daily_packets/<date>/`; we use its name as the date
    string so the renderer can scope its outputs under
    `state/reels_lane_a/<date>/`.

    Failures are swallowed and surfaced as `skipped_reason` — one bad Reel
    must not block the rest of the day's packet from posting.
    """
    from ..reels_engine.render_for_packet import render_packet_block

    date_str = out_dir.name
    rendered = render_packet_block(
        block,
        block_index=idx,
        date_str=date_str,
        dry_run=_REELS_DRY_RUN,
    )
    if rendered.mp4_path is None:
        return RenderedAsset(
            idx, block.h2_line, [],
            skipped_reason=rendered.skipped_reason or "reel render returned no path",
        )
    return RenderedAsset(idx, block.h2_line, [rendered.mp4_path])


def _render_single(
    idx: int,
    block: ParsedBlock,
    channel: str,
    out_dir: Path,
    backend: str,
    perf_hint: str,
    overlay_style: str,
) -> list[str]:
    """Render one image for a non-carousel block."""
    headline, sub = _headline_and_sub(block)
    prompt = _build_prompt(block.image_brief or "", headline, sub, channel, perf_hint)
    image_path = _generate(prompt, channel=channel, backend=backend, draft_id=f"{idx:02d}_{_safe_label(channel)}")
    overlay_path = _maybe_overlay(image_path, headline, overlay_style)
    final_path = overlay_path or image_path
    return [_relocate(final_path, out_dir, f"{idx:02d}_single.png")]


def _render_carousel(
    idx: int,
    block: ParsedBlock,
    channel: str,
    out_dir: Path,
    backend: str,
    perf_hint: str,
    overlay_style: str,
) -> list[str]:
    """Render one image per row of the slide-briefs table."""
    if not block.slide_briefs:
        # Carousel block but no slide briefs — render a single hero instead
        return _render_single(idx, block, channel, out_dir, backend, perf_hint, overlay_style)

    # IG carousels use 4:5 portrait (matches the channel default already)
    paths: list[str] = []
    for slide_idx, slide in enumerate(block.slide_briefs):
        headline = slide.get("headline", "").strip()
        sub = slide.get("sub / body", "").strip() or slide.get("sub", "").strip()
        prompt = _build_prompt(block.image_brief or "", headline, sub, channel, perf_hint)
        try:
            image_path = _generate(
                prompt,
                channel=channel,
                backend=backend,
                draft_id=f"{idx:02d}_slide{slide_idx + 1:02d}",
            )
        except Exception as exc:
            print(f"    [render] slide {slide_idx + 1} failed: {exc}")
            continue
        overlay_path = _maybe_overlay(image_path, headline, overlay_style)
        final_path = overlay_path or image_path
        paths.append(_relocate(final_path, out_dir, f"{idx:02d}_slide{slide_idx + 1:02d}.png"))
    return paths


def _headline_and_sub(block: ParsedBlock) -> tuple[str, str]:
    """Pull a short headline and sub line out of the block's image brief.

    The packet's image briefs are written like 'Headline (Playfair):
    "X." Sub (DM Sans): "Y."'. We cheap-parse those quoted strings; if none,
    fall back to the first sentence of the copy.
    """
    brief = block.image_brief or ""
    quoted = re.findall(r'"([^"]{4,140})"', brief)
    if len(quoted) >= 2:
        return quoted[0], quoted[1]
    if len(quoted) == 1:
        return quoted[0], ""
    # Fallback: pull the first short sentence of the copy as the headline
    first_sentence = (block.copy or "").split(".")[0].strip()
    return first_sentence[:120], ""


_FOOD_HINTS = (
    "breakfast", "dinner", "lunch", "meal", "food", "fruit", "bread",
    "cooking", "kitchen", "recipe", "snack", "baking", "coffee", "tea",
)

_PEOPLE_HINTS = (
    "people", "team", "customer", "family", "friend", "parent", "someone",
    "tired", "stress", "mood", "feel", "feeling", "happy",
)


def _has_word(text: str, words: tuple[str, ...]) -> bool:
    return any(re.search(rf"\b{word}s?\b", text) for word in words)


def _scene_for(headline: str, sub: str) -> str:
    """Pick the kind of scene from the slide's words: food, a person, or
    objects. Returns a composition directive for the image model."""
    text = f"{headline} {sub}".lower()
    is_food = _has_word(text, _FOOD_HINTS)
    is_people = _has_word(text, _PEOPLE_HINTS)

    if is_food and not is_people:
        return (
            "Composition: top-down flat-lay food photography on a matte "
            "surface. No people, no faces. Left third stays clean negative "
            "space so a text overlay card can sit there without competing "
            "with the food."
        )
    if is_people:
        return (
            "Composition: one adult who fits the brand's audience as the "
            "subject, occupying the right two-thirds. Left third stays calmer / "
            "negative space for a text overlay card. Soft focus, editorial "
            "lifestyle framing, no overt branding."
        )
    return (
        "Composition: editorial still-life or object-focused scene with "
        "natural texture. No people, no faces "
        "unless the headline specifically calls for one. Left third stays "
        "calmer / negative space for a text overlay card."
    )


def _build_prompt(brief: str, headline: str, sub: str, channel: str, perf_hint: str) -> str:
    """Compose the image prompt: the brand from config/brand.yaml, a scene that
    suits the slide, and clear space on the left for the text card.
    """
    aspect = _aspect_for_channel(channel)
    scene = _scene_for(headline, sub)
    parts = [
        f"Editorial photograph in {aspect} aspect ratio for the brand below.",
        brand.look(),
        scene,
        "Avoid: any rendered text, watermarks, logos, generic stock photo aesthetics, oversaturated colours, 3D renders.",
    ]
    if headline:
        parts.append(f"Visual concept anchored to: \"{headline}\".")
    if sub:
        parts.append(f"Supporting concept: \"{sub}\".")
    if brief:
        # Trim the brief to the first 280 chars; longer briefs confuse the model
        parts.append(f"Brief: {brief[:280]}")
    if perf_hint:
        parts.append(f"What is currently working for similar posts: {perf_hint}")
    return " ".join(parts)


def _aspect_for_channel(channel: str) -> str:
    """Map channel → human-readable aspect-ratio hint for the prompt.

    Gemini's image model takes free-text prompts, so the aspect ratio is a
    suggestion rather than a guarantee. Stating it explicitly tilts the model
    toward the right shape; downstream we accept whatever comes back rather
    than re-render on mismatch (free tier rate limits).
    """
    return {
        "linkedin_brand": "16:9 landscape",
        "linkedin_personal": "16:9 landscape",
        "x_personal": "16:9 landscape",
        "substack_personal": "16:9 landscape",
        "instagram_brand": "4:5 portrait",
        "instagram_brand_carousel": "4:5 portrait",
        "instagram_brand_reel": "9:16 vertical",
        "instagram_brand_story": "9:16 vertical",
        "linkedin_brand_carousel": "4:5 portrait",
    }.get(channel, "4:5 portrait")


def _generate(prompt: str, *, channel: str, backend: str, draft_id: str) -> str:
    """Dispatch to the configured image backend; return the saved file path."""
    if backend == "gemini":
        from .generate_gemini import generate_image_gemini_checked
        result = generate_image_gemini_checked(prompt, channel=channel, draft_id=draft_id)
        return result["image_path"]
    if backend == "draw_things":
        from .generate import generate_image
        result = generate_image(prompt, channel=channel, draft_id=draft_id)
        return result["image_path"]
    raise ValueError(
        f"Unknown image backend {backend!r}. Set IMAGE_BACKEND=gemini or draw_things."
    )


def _maybe_overlay(image_path: str, headline: str, style: str) -> str | None:
    """Add the text card if a usable headline exists."""
    if not headline:
        return None
    spec = {"template": "pull_quote", "pull_quote": headline}
    return overlay.compose_overlay(image_path, spec, style=style)


def _safe_label(s: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "_", s).strip("_")


def _relocate(src_path: str, out_dir: Path, target_name: str) -> str:
    """Move/rename the generated file under the per-date out_dir."""
    src = Path(src_path)
    dest = out_dir / target_name
    if src.resolve() == dest.resolve():
        return str(dest)
    dest.write_bytes(src.read_bytes())
    try:
        src.unlink()
    except OSError:
        pass
    return str(dest)


# ---- recent-performance hook (stub for now) ---------------------------------


def _recent_perf_hint(for_date: str) -> str:
    """Hook for "what's pulling on this brand right now."

    Today: returns "" (no signal yet; first post hasn't gone out). Once Postiz
    analytics + IG insights pulls land, this should look at the last 2-3 days
    of metrics for the same channel mix and surface a one-line, prompt-friendly
    hint like "carousels with single-line headlines outperformed
    photo-heavy text overlays last week." That hint flows into the image
    generation prompt without changing the packet brief.

    Keep this function alive even when empty — it is the seam where the
    learning loop attaches.
    """
    return ""


# ---- CLI --------------------------------------------------------------------


def main() -> None:
    p = argparse.ArgumentParser(description="Render images for a daily packet date.")
    p.add_argument("--date", required=True, help="Packet date, e.g. 2026-04-26")
    p.add_argument("--out-root", help="Override default generated_images/daily_packets")
    p.add_argument(
        "--backend",
        choices=["gemini", "draw_things"],
        help="Override IMAGE_BACKEND. Default reads from settings.",
    )
    p.add_argument(
        "--overlay-style",
        choices=[overlay.STYLE_CARD, overlay.STYLE_CLEAN],
        default=overlay.STYLE_CARD,
    )
    args = p.parse_args()

    out_root = Path(args.out_root) if args.out_root else None
    t0 = time.monotonic()
    rendered = render_date(
        args.date,
        out_root=out_root,
        backend=args.backend,
        overlay_style=args.overlay_style,
    )
    elapsed = time.monotonic() - t0

    print(f"\n=== Rendered {len([r for r in rendered if r.image_paths])}/{len(rendered)} blocks in {elapsed:.1f}s ===\n")
    for r in rendered:
        if r.image_paths:
            print(f"  [{r.block_index:02d}] {r.block_h2[:70]}")
            for path in r.image_paths:
                print(f"        → {path}")
        else:
            print(f"  [{r.block_index:02d}] {r.block_h2[:70]}  (skipped: {r.skipped_reason})")


if __name__ == "__main__":
    main()
