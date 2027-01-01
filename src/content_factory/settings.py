from pathlib import Path

from dotenv import load_dotenv
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "config"

# Some modules read os.environ directly (REELS_DRY_RUN, SLACK_CHANNEL_*_ID).
# Without this, those lines in .env are silently ignored. Real env vars win.
load_dotenv(REPO_ROOT / ".env")


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(REPO_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- Core ---
    voyage_api_key: str = Field(default="", alias="VOYAGE_API_KEY")

    # --- Bedrock (Claude via AWS) ---
    aws_access_key_id: str = Field(default="", alias="AWS_ACCESS_KEY_ID")
    aws_secret_access_key: str = Field(default="", alias="AWS_SECRET_ACCESS_KEY")
    bedrock_region: str = Field(default="ap-south-1", alias="BEDROCK_REGION")
    bedrock_model: str = Field(
        default="global.anthropic.claude-opus-4-6-v1",
        alias="BEDROCK_MODEL",
    )

    # --- Database ---
    database_url: str = Field(
        default="postgresql://content_factory:content_factory@localhost:5433/content_factory",
        alias="DATABASE_URL",
    )
    redis_url: str = Field(default="redis://localhost:6380/0", alias="REDIS_URL")

    # --- GitHub (optional copy of the calendar) ---
    # Token with `contents:write` on the repo named in GITHUB_CALENDAR_REPO.
    # Used to save the refreshed calendar there. Leave both blank to skip it.
    github_content_token: str = Field(default="", alias="GITHUB_CONTENT_TOKEN")
    github_calendar_repo: str = Field(
        default="", alias="GITHUB_CALENDAR_REPO"
    )
    github_calendar_path: str = Field(
        default="content_drafts/CONTENT_CALENDAR_15_DAYS.md",
        alias="GITHUB_CALENDAR_PATH",
    )
    github_calendar_branch: str = Field(default="main", alias="GITHUB_CALENDAR_BRANCH")

    # --- Slack ---
    slack_webhook_url: str = Field(default="", alias="SLACK_WEBHOOK_URL")
    slack_channel_content: str = Field(default="#content", alias="SLACK_CHANNEL_CONTENT")
    slack_channel_briefs: str = Field(default="#content-briefs", alias="SLACK_CHANNEL_BRIEFS")
    slack_bot_token: str = Field(default="", alias="SLACK_BOT_TOKEN")
    slack_signing_secret: str = Field(default="", alias="SLACK_SIGNING_SECRET")

    # --- Reference Reels (Slack-curated Instagram/TikTok references) ---
    slack_channel_references_id: str = Field(
        default="", alias="SLACK_CHANNEL_REFERENCES_ID"
    )
    gemini_model: str = Field(
        default="gemini-2.5-flash", alias="GEMINI_MODEL"
    )
    gemini_pro_model: str = Field(
        default="gemini-2.5-pro", alias="GEMINI_PRO_MODEL"
    )
    critic_v2_enabled: bool = Field(
        default=True, alias="CRITIC_V2_ENABLED"
    )
    critic_v2_dm_user_id: str = Field(
        default="", alias="CRITIC_V2_DM_USER_ID"  # who gets video QA messages
    )
    # v2 Orchestrator flag. Default False so merging doesn't flip
    # production renders; cutover after calibration gate (>=80% human
    # agreement on >=5 reels). When True, render_for_packet dispatches
    # to orchestrator.run_v2 instead of pipeline.run_lane_a.
    reels_orchestrator_v2_enabled: bool = Field(
        default=False, alias="REELS_ORCHESTRATOR_V2_ENABLED"
    )
    reference_reels_s3_prefix: str = Field(
        default="references/", alias="REFERENCE_REELS_S3_PREFIX"
    )
    reference_reels_max_duration_sec: int = Field(
        default=120, alias="REFERENCE_REELS_MAX_DURATION_SEC"
    )
    reference_reels_max_bytes: int = Field(
        default=524288000, alias="REFERENCE_REELS_MAX_BYTES"
    )

    # --- Publishing ---
    postiz_base_url: str = Field(default="http://cf_postiz:3000", alias="POSTIZ_BASE_URL")
    postiz_api_key: str = Field(default="", alias="POSTIZ_API_KEY")
    postiz_channel_linkedin_brand: str = Field(default="", alias="POSTIZ_CHANNEL_LINKEDIN_BRAND")
    postiz_channel_linkedin_personal: str = Field(
        default="", alias="POSTIZ_CHANNEL_LINKEDIN_PERSONAL"
    )
    postiz_channel_x_personal: str = Field(default="", alias="POSTIZ_CHANNEL_X_PERSONAL")
    postiz_channel_instagram_brand: str = Field(default="", alias="POSTIZ_CHANNEL_INSTAGRAM_BRAND")

    # Cloudinary — IG media host. Postiz's local /uploads and R2 pub-*.r2.dev
    # URLs are both blocked by Meta's IG content-publish classifier; Cloudinary
    # URLs (res.cloudinary.com/...) pass. We upload IG media to Cloudinary
    # ourselves before scheduling the Postiz post so `image[].path` carries a
    # Cloudinary URL Meta will fetch.
    cloudinary_cloud_name: str = Field(default="", alias="CLOUDINARY_CLOUD_NAME")
    cloudinary_api_key: str = Field(default="", alias="CLOUDINARY_API_KEY")
    cloudinary_api_secret: str = Field(default="", alias="CLOUDINARY_API_SECRET")

    # Once anyone approves a packet card in #content, the signoff poller can
    # push it to Postiz at the scheduled time. Off by default so nothing goes
    # live until you turn it on.
    auto_publish_on_all_clear: bool = Field(default=False, alias="AUTO_PUBLISH_ON_ALL_CLEAR")

    # Hard halt for Instagram auto-publish — flipped True  while
    # we're still iterating on Reel quality (subtitles + pronunciation +
    # script). The signoff poller checks this before pushing to Postiz for
    # any `instagram_*` channel; non-IG channels are unaffected. Flip to
    # False (or set INSTAGRAM_PUBLISH_PAUSED=false in .env) once we're
    # confident in 2-3 published reels.
    instagram_publish_paused: bool = Field(default=True, alias="INSTAGRAM_PUBLISH_PAUSED")

    # --- Substack (email-in for Phase 1) ---
    substack_publish_email: str = Field(default="", alias="SUBSTACK_PUBLISH_EMAIL")
    substack_site_url: str = Field(
        default="", alias="SUBSTACK_SITE_URL"
    )

    # --- Reddit ---
    reddit_client_id: str = Field(default="", alias="REDDIT_CLIENT_ID")
    reddit_client_secret: str = Field(default="", alias="REDDIT_CLIENT_SECRET")
    reddit_user_agent: str = Field(default="content-factory/0.1", alias="REDDIT_USER_AGENT")

    # --- Calendar Director ---
    calendar_director_enabled: bool = Field(default=True, alias="CALENDAR_DIRECTOR_ENABLED")
    calendar_director_paused: bool = Field(default=False, alias="CALENDAR_DIRECTOR_PAUSED")
    trends_reddit_enabled: bool = Field(default=True, alias="TRENDS_REDDIT_ENABLED")
    trends_google_news_enabled: bool = Field(default=True, alias="TRENDS_GOOGLE_NEWS_ENABLED")
    trends_x_enabled: bool = Field(default=False, alias="TRENDS_X_ENABLED")
    trends_ig_enabled: bool = Field(default=False, alias="TRENDS_IG_ENABLED")
    trends_relevance_threshold: float = Field(default=0.7, alias="TRENDS_RELEVANCE_THRESHOLD")
    trends_in_flight_freeze_hours: int = Field(default=48, alias="TRENDS_IN_FLIGHT_FREEZE_HOURS")
    trends_director_dry_run: bool = Field(default=True, alias="TRENDS_DIRECTOR_DRY_RUN")

    # --- Briefs Google Drive folder ---
    # Prefer BRIEFS_DRIVE_FOLDER_ID (Drive API, works on headless
    # servers). BRIEFS_LOCAL_PATH is the Mac dev fallback using
    # Google Drive File Stream. Watcher picks Drive API if both are set.
    briefs_drive_folder_id: str = Field(
        default="", alias="BRIEFS_DRIVE_FOLDER_ID"
    )
    briefs_local_path: str = Field(default="", alias="BRIEFS_LOCAL_PATH")

    # --- Published posts Google Drive folder (the canonical "what actually
    # went live" archive; drop final edited versions here). These
    # become the highest-priority voice anchors for future drafting.
    published_posts_drive_folder_id: str = Field(
        default="", alias="PUBLISHED_POSTS_DRIVE_FOLDER_ID"
    )
    published_posts_local_path: str = Field(
        default="",
        alias="PUBLISHED_POSTS_LOCAL_PATH",
    )

    # --- Your own documents ---
    content_factory_docs_path: str = Field(
        default=str(REPO_ROOT.parent),
        alias="CONTENT_FACTORY_DOCS_PATH",
    )

    # --- Image generation ---
    google_ai_api_key: str = Field(default="", alias="GOOGLE_AI_API_KEY")
    image_backend: str = Field(
        default="gemini",  # "gemini" | "draw_things"
        alias="IMAGE_BACKEND",
    )
    gemini_image_model: str = Field(
        default="gemini-3.1-flash-image-preview",
        alias="GEMINI_IMAGE_MODEL",
    )
    draw_things_api_url: str = Field(default="http://127.0.0.1:7860", alias="DRAW_THINGS_API_URL")
    generated_images_path: str = Field(
        default=str(REPO_ROOT / "generated_images"),
        alias="GENERATED_IMAGES_PATH",
    )

    # --- Google Docs API (OAuth2 installed-app flow) ---
    gdoc_oauth_client_path: str = Field(
        default=str(REPO_ROOT / "credentials" / "gdoc_oauth_client.json"),
        alias="GDOC_OAUTH_CLIENT_PATH",
    )
    gdoc_token_path: str = Field(
        default=str(REPO_ROOT / "credentials" / "gdoc_token.json"),
        alias="GDOC_TOKEN_PATH",
    )

    # --- Reels: where video files are kept while they are processed ---
    reels_s3_bucket: str = Field(default="", alias="REELS_S3_BUCKET")
    reels_s3_region: str = Field(default="ap-south-1", alias="REELS_S3_REGION")

    # --- Voice ---
    elevenlabs_api_key: str = Field(default="", alias="ELEVENLABS_API_KEY")
    elevenlabs_voice_id: str = Field(
        default="", alias="ELEVENLABS_VOICE_ID"  # the voice the reels use
    )
    elevenlabs_model: str = Field(
        # eleven_multilingual_v2 handles most accents cleanly; v3 once
        # we benchmark and confirm pronunciation holds for special terms.
        default="eleven_multilingual_v2",
        alias="ELEVENLABS_MODEL",
    )

    # Hedra is the production talking-head engine (image + audio -> MP4).
    # Replaced Kling+Wav2Lip on 2026-04-28: Wav2Lip's mouth quality and the
    # 3-clip-stitch architecture both failed our brand bar; Hedra Avatar
    # handles motion + lip-sync + scene preservation in a single render.
    # Avatar = talking-head, no duration cap; Omnia = motion-heavy <=8s.
    hedra_api_key: str = Field(default="", alias="HEDRA_API_KEY")
    hedra_model_id: str = Field(
        default="26f0fc66-152b-40ab-abed-76c43df99bc8",  # Hedra Avatar
        alias="HEDRA_MODEL_ID",
    )
    hedra_resolution: str = Field(default="720p", alias="HEDRA_RESOLUTION")
    hedra_aspect_ratio: str = Field(default="9:16", alias="HEDRA_ASPECT_RATIO")

    # --- Crawler (optional research library) ---
    # An HTTP service that returns approved research papers. Used to pull
    # papers in as ideas and to find citations while writing. Blank = off.
    crawler_base_url: str = Field(
        default="", alias="CRAWLER_BASE_URL"
    )
    crawler_api_key: str = Field(default="", alias="CRAWLER_API_KEY")
    crawler_default_niche_slug: str = Field(default="", alias="CRAWLER_DEFAULT_NICHE_SLUG")

    # --- Observability ---
    sentry_dsn: str = Field(default="", alias="SENTRY_DSN")

    # --- Budget ---
    daily_token_budget_usd: float = Field(default=150.0, alias="DAILY_TOKEN_BUDGET_USD")

    # --- Drafting API (HTTP access for other tools) ---
    drafting_api_shared_secret: str = Field(
        default="", alias="DRAFTING_API_SHARED_SECRET"
    )


settings = Settings()
