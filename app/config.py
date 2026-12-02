"""Central configuration.

Every tunable number in AeroMind lives here rather than being scattered as a
magic constant through the simulator and the safety engine. Two reasons:

1. The safety engine and the simulator must agree on the physics. If the
   simulator drains 4% of battery per kilometre but the safety engine assumes
   3%, every feasibility check is quietly wrong.
2. Evaluation (Phase 12) sweeps these values to show how the system behaves
   under a tighter or looser reserve. That only works if there is one place to
   change them.

Values are read from the environment (see ``.env.example``) with sane defaults,
so Phase 1 runs with no ``.env`` file at all.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Optional

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings, loaded from environment variables or ``.env``."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- general -----------------------------------------------------------
    app_env: str = "local"
    log_level: str = "INFO"

    # --- Phase 2: database -------------------------------------------------
    database_url: str = "postgresql+psycopg://aeromind:aeromind@localhost:5432/aeromind"

    # A separate database for the integration tests. They truncate every table
    # between cases, so pointing this at the development database would wipe
    # it. Kept as its own setting precisely so that cannot happen by accident.
    test_database_url: str = (
        "postgresql+psycopg://aeromind:aeromind@localhost:5432/aeromind_test"
    )

    # Echo every statement to the log. Useful when working out why a write did
    # not land; far too noisy to leave on.
    db_echo: bool = False
    db_pool_size: int = Field(default=5, ge=1)

    # --- Phases 4-5, 10: Gemini -------------------------------------------
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.8-flash"
    gemini_vision_model: str = "gemini-3.8-flash"

    # --- Phase 4: LLM provider --------------------------------------------
    # Provider-neutral names, so adding a second provider later is a new class
    # in app/llm/ rather than an edit in every agent. The GEMINI_* settings
    # above still work and act as the fallback, which keeps every existing
    # .env file valid.
    llm_provider: str = "gemini"
    llm_model: str = ""
    llm_api_key: str = ""
    llm_temperature: float = Field(default=0.1, ge=0, le=2)
    llm_timeout_seconds: float = Field(default=30.0, gt=0)
    llm_max_retries: int = Field(default=2, ge=0)

    # When an LLM IS configured and a call fails, should the deterministic
    # path stand in? Off by default: a failed agent should escalate to a
    # human, not quietly produce something that reads like real analysis.
    # When on, the output is stamped produced_by="deterministic-fallback" so
    # it can never be mistaken for agent reasoning.
    llm_fallback_to_deterministic: bool = False

    @property
    def resolved_llm_api_key(self) -> str:
        """LLM_API_KEY, falling back to GEMINI_API_KEY."""
        return self.llm_api_key or self.gemini_api_key

    @property
    def resolved_llm_model(self) -> str:
        """LLM_MODEL, falling back to GEMINI_MODEL."""
        return self.llm_model or self.gemini_model

    # --- Phase 10: vision --------------------------------------------------
    # Off removes visual analysis entirely: no frame is read, no call is made,
    # and the workflow behaves exactly as it did in Phase 9.
    vision_enabled: bool = True
    vision_provider: str = "gemini"
    # The model that looks is a separate choice from the model that reasons —
    # GEMINI_VISION_MODEL above — and may reasonably be a cheaper one.
    vision_api_key: str = ""
    vision_temperature: float = Field(default=0.0, ge=0, le=2)
    vision_timeout_seconds: float = Field(default=30.0, gt=0)
    vision_max_retries: int = Field(default=1, ge=0)

    # --- Phase 8: Pinecone -------------------------------------------------
    pinecone_api_key: str = ""
    pinecone_index: str = "aeromind-ops"
    pinecone_environment: str = "us-east-1"
    # One namespace inside one index holds the whole corpus. Six short SOPs do
    # not need more, and a second index would be a second thing to keep in step.
    pinecone_namespace: str = "operational-knowledge"

    # --- Phase 8: embeddings ----------------------------------------------
    # Separate from LLM_PROVIDER on purpose: the model that reasons and the
    # model that embeds are different choices, and changing one should not
    # silently change the other. The key falls back to the LLM's.
    embedding_provider: str = "gemini"
    embedding_model: str = "gemini-embedding-001"
    # Must match the index. An index built at one dimension cannot accept
    # vectors of another, so ingestion checks this rather than discovering it
    # one upsert at a time.
    embedding_dimension: int = Field(default=3072, ge=8, le=8192)
    embedding_api_key: str = ""

    # --- Phase 8: retrieval ------------------------------------------------
    # Small on purpose. The goal is the two or three passages that bear on this
    # incident, not the corpus.
    rag_top_k: int = Field(default=4, ge=1, le=20)
    # Below this cosine score a match is noise. An empty result is a valid and
    # useful answer: the decision agent reasons from structured state alone and
    # records that it had no procedure to cite.
    #
    # Left unset it defers to the embedding provider, because a similarity
    # threshold is a property of the vector space rather than of this
    # application: scores from a semantic model and scores from the local
    # lexical one are not on the same scale, and one number cannot be right
    # for both. Set it to override either.
    rag_score_threshold: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    # Characters, not tokens — the corpus is Markdown and the split is
    # heading-aware, so this only bounds sections that are long on their own.
    rag_chunk_size: int = Field(default=900, ge=200, le=4000)
    rag_chunk_overlap: int = Field(default=150, ge=0, le=1000)

    @field_validator("rag_score_threshold", mode="before")
    @classmethod
    def _blank_threshold_means_unset(cls, value):
        """``RAG_SCORE_THRESHOLD=`` in a .env file means "let the provider decide".

        Without this, copying .env.example to .env and leaving the line blank
        would fail validation on startup — an empty environment variable is a
        string, not an absent one.
        """
        if isinstance(value, str) and not value.strip():
            return None
        return value

    # --- Phase 13: observability -------------------------------------------
    # How log records are rendered. "text" for a human at a terminal, "json"
    # for anything that ingests them. The fields are the same either way; only
    # the formatter differs.
    log_format: str = "text"

    # LangSmith, under the names the installed SDK actually reads. It resolves
    # LANGSMITH_* first and falls back to LANGCHAIN_*, so both spellings are
    # accepted here and both are exported when tracing is switched on — the
    # behaviour should not depend on which version of the SDK resolved.
    langsmith_tracing: bool = False
    langsmith_api_key: str = ""
    langsmith_project: str = "aeromind"
    langsmith_endpoint: str = ""

    # Deprecated spellings, kept because they are what `.env.example` shipped
    # with before this phase and because the SDK still honours them. Neither
    # is read directly: the resolvers below decide.
    langchain_tracing_v2: bool = False
    langchain_project: str = ""

    # When tracing is on, the SDK uploads prompts and completions — that is
    # what it is for. These turn that off while keeping the run structure,
    # for a deployment where the prompts are the sensitive part.
    langsmith_hide_inputs: bool = False
    langsmith_hide_outputs: bool = False

    @property
    def langsmith_tracing_enabled(self) -> bool:
        """Tracing is on if either spelling says so."""
        return bool(self.langsmith_tracing or self.langchain_tracing_v2)

    @property
    def resolved_langsmith_api_key(self) -> str:
        return self.langsmith_api_key

    @property
    def resolved_langsmith_project(self) -> str:
        """The project name, preferring the current spelling."""
        return self.langsmith_project or self.langchain_project or "aeromind"

    # --- Phase 14: API -----------------------------------------------------
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    api_base_url: str = "http://localhost:8000"

    # Browser origins allowed to call the API. **Empty by default**, which
    # installs no CORS middleware at all — a cross-origin browser request is
    # refused rather than quietly permitted. Phase 15's dashboard sets this to
    # its own origin. A comma-separated list; "*" is accepted for local
    # development and is a deliberate choice a deployment has to make, never
    # the default.
    cors_allowed_origins: str = ""
    cors_allow_credentials: bool = False

    @property
    def cors_origins(self) -> list[str]:
        """The configured origins, parsed. Empty means CORS stays off."""
        return [origin.strip() for origin in self.cors_allowed_origins.split(",") if origin.strip()]

    # --- flight model ------------------------------------------------------
    # Percent of battery consumed per kilometre of level travel. A deliberately
    # simple linear model: the point of AeroMind is the decision layer, not
    # aerodynamics. Keeping it linear also keeps every feasibility check
    # explainable in an interview.
    battery_percent_per_km: float = Field(default=4.0, gt=0)

    # Percent of battery consumed per minute of hovering / on-station work.
    battery_percent_per_minute_hover: float = Field(default=0.8, gt=0)

    # Battery held back on every feasibility calculation. A drone is only
    # considered able to reach a location if it arrives with at least this
    # much left. This is what stops "battery < 20% -> land" from being the
    # whole safety story.
    battery_safety_reserve: float = Field(default=15.0, ge=0, le=100)

    # Below this, a battery incident is raised as CRITICAL rather than WARNING.
    battery_critical_threshold: float = Field(default=20.0, ge=0, le=100)

    # Below this, the simulator raises a WARNING-severity battery incident.
    battery_warning_threshold: float = Field(default=35.0, ge=0, le=100)

    # --- decision / safety thresholds (Phases 5-6) ------------------------
    # Decision confidence below which the workflow escalates to a human.
    hitl_confidence_threshold: float = Field(default=0.6, ge=0, le=1)

    # Minimum battery a candidate drone must have before the resource agent
    # will offer it as a replacement at all.
    min_replacement_battery: float = Field(default=40.0, ge=0, le=100)

    # --- Phase 6: safety and HITL -----------------------------------------
    # Some actions have consequences outside the fleet and should be confirmed
    # by a person even when every deterministic check passes. Raising a
    # security alert is the obvious one: it pulls in people who are not part
    # of this system.
    safety_require_human_for_security_alert: bool = True

    # Dispatching an extra aircraft commits a shared resource. Off by default —
    # the deterministic checks cover the flight safety of it — but a site with
    # a tighter policy can turn it on without touching code.
    safety_require_human_for_dispatch: bool = False

    # A human approval authorises a proposed action; it does not suspend
    # validation. With this on (the default), the engine re-runs its checks
    # after the human answers, so state that changed while the operator was
    # deciding still blocks execution.
    safety_recheck_after_human_approval: bool = True

    # --- recovery policy (Phase 7) ----------------------------------------
    # How many replacement drones one recovery may try before giving up. The
    # first choice is attempt 1, so the default of 2 means "if the chosen
    # replacement is refused at the point of execution, try the next viable
    # candidate once, then stop". A bounded number rather than "keep trying":
    # an autonomous system that retries indefinitely is one that never
    # escalates.
    recovery_max_attempts: int = Field(default=2, ge=1, le=5)

    # --- Phase 9: incident memory -----------------------------------------
    # Off switches the memory node out of the graph entirely; the workflow then
    # behaves exactly as it did in Phase 8.
    memory_enabled: bool = True
    # How many precedents reach the decision agent. Small on purpose: the goal
    # is the two or three comparable incidents, not the whole history.
    memory_top_k: int = Field(default=3, ge=1, le=20)
    # How far back a precedent is still worth citing.
    memory_lookback_days: int = Field(default=90, ge=1)
    # The recurrence window is deliberately shorter than the lookback: a
    # precedent from three months ago is useful context, but "three times in
    # three months" is not a pattern worth flagging.
    memory_recurrence_window_days: int = Field(default=14, ge=1)
    memory_recurrence_threshold: int = Field(default=3, ge=2)

    # --- maintenance thresholds (Phase 11) --------------------------------
    # Every threshold the maintenance review uses lives here. They are meant
    # to be arguable — a site that flies more will want them higher — and
    # having them in one place is what makes them arguable rather than buried.
    #
    # Off skips the review entirely and applies no fleet constraint.
    maintenance_enabled: bool = True

    # Number of incidents of the same type within the lookback window that
    # counts as "recurring" and triggers a maintenance recommendation.
    maintenance_recurrence_threshold: int = Field(default=3, ge=1)
    maintenance_lookback_days: int = Field(default=30, ge=1)

    # Missions this drone started and did not finish, inside the window.
    maintenance_incomplete_mission_threshold: int = Field(default=3, ge=1)
    # Incidents on this drone that needed a recovery to resolve.
    maintenance_recovery_threshold: int = Field(default=3, ge=1)
    # Distinct *kinds* of critical incident. Three different critical faults on
    # one airframe is a different worry from three of the same one, and a
    # lower count is enough to justify a look.
    maintenance_distinct_critical_threshold: int = Field(default=2, ge=1)


@lru_cache
def get_settings() -> Settings:
    """Return the process-wide settings singleton.

    Cached so that reading configuration is free at every call site, and so
    tests can override it with ``get_settings.cache_clear()``.
    """
    return Settings()
