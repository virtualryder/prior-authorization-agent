"""
Configuration module.

All env-driven settings are surfaced through a single `Settings` object so the
rest of the code never reads os.environ directly. Same pattern as the 311
agent: keeps tests parameterizable and the deployment story 12-factor-clean.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

# Load .env once at import time. python-dotenv is a no-op in environments
# (CI, Docker) where the env is already populated.
load_dotenv()


# ── Paths ────────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
POLICIES_DIR = DATA_DIR / "policies"
PATIENTS_DIR = DATA_DIR / "patients"
SAMPLE_REQUESTS_DIR = DATA_DIR / "sample_requests"
OUTPUT_DIR = DATA_DIR / "output"

CHROMA_PERSIST_DIR = Path(os.getenv("CHROMA_PERSIST_DIR", DATA_DIR / "chroma"))

# `AUDIT_LOG_DIR` is env-overridable so production deployments can point it
# at a mounted volume (Railway, ECS, K8s PV). Default for local dev is data/audit.
AUDIT_LOG_DIR = Path(os.getenv("AUDIT_LOG_DIR", DATA_DIR / "audit"))


@dataclass(frozen=True)
class Settings:
    """Immutable runtime settings — instantiated once via `get_settings()`."""

    # LLM
    anthropic_api_key: str
    anthropic_model: str

    # Service identity
    service_name: str
    service_env: str

    # Provider org (appears on letterhead of generated PA letters)
    provider_org_name: str
    provider_org_phone: str
    provider_org_fax: str
    provider_org_npi: str

    # LangSmith (optional)
    langsmith_tracing: bool
    langsmith_project: str | None

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            anthropic_api_key=os.getenv("ANTHROPIC_API_KEY", ""),
            anthropic_model=os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-5-20250929"),
            service_name=os.getenv("SERVICE_NAME", "prior-auth-agent"),
            service_env=os.getenv("SERVICE_ENV", "development"),
            provider_org_name=os.getenv("PROVIDER_ORG_NAME", "Midwest Specialty Clinic"),
            provider_org_phone=os.getenv("PROVIDER_ORG_PHONE", "555-0100"),
            provider_org_fax=os.getenv("PROVIDER_ORG_FAX", "555-0101"),
            provider_org_npi=os.getenv("PROVIDER_ORG_NPI", "1234567890"),
            langsmith_tracing=os.getenv("LANGSMITH_TRACING", "").lower() == "true",
            langsmith_project=os.getenv("LANGSMITH_PROJECT"),
        )


_settings: Settings | None = None


def get_settings() -> Settings:
    """Return a cached Settings instance and ensure runtime dirs exist."""
    global _settings
    if _settings is None:
        _settings = Settings.from_env()
        AUDIT_LOG_DIR.mkdir(parents=True, exist_ok=True)
        CHROMA_PERSIST_DIR.mkdir(parents=True, exist_ok=True)
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    return _settings


# ── Domain constants ─────────────────────────────────────────────────────────

#: Minimum confidence a criterion evaluation must have before the agent will
#: cite it as "met" without flagging for clinician review.
MIN_EVIDENCE_CONFIDENCE: float = 0.70

#: Maximum number of citation-verifier redraft cycles before forcing human review.
#: Prevents infinite loops if the LLM keeps producing unsupported citations.
MAX_VERIFIER_CYCLES: int = 2

#: If a policy criterion is marked "required" and our evaluation is anything
#: other than "met" with confidence above MIN_EVIDENCE_CONFIDENCE, route to
#: clinician review before drafting. Soft criteria can be partial.
REQUIRED_CRITERION_TYPES: frozenset[str] = frozenset({"required", "must_have"})
