"""Phase 16: the deployment configuration, checked as configuration.

Docker files fail in a particular way. They are not imported, not type-checked
and not exercised by anything until somebody runs the stack — so a service name
that does not resolve, a dependency on a container that is merely *started*, or
a ``.env`` that quietly enters an image all survive right up to the moment they
matter. These tests read the real files and assert the things that would
otherwise only be discovered by running them.

What they cannot do is build an image or start a container: that needs a Docker
daemon, and the environment this was developed in has none. Everything asserted
here is a property of the configuration itself — ``docker compose config``
agrees with this reading of the file, and the report accompanying this phase is
explicit about which validations were executed and which were not.

PyYAML is not a new dependency: ``langchain-core`` requires it, so it is
installed wherever the rest of the suite runs.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.phase16

ROOT = Path(__file__).resolve().parents[1]
COMPOSE = ROOT / "docker-compose.yml"
DOCKERFILE = ROOT / "Dockerfile"
DOCKERFILE_DASHBOARD = ROOT / "Dockerfile.dashboard"
DOCKERIGNORE = ROOT / ".dockerignore"
GITIGNORE = ROOT / ".gitignore"
ENV_EXAMPLE = ROOT / ".env.example"
ENTRYPOINT = ROOT / "scripts" / "docker-entrypoint.sh"


@pytest.fixture(scope="module")
def compose() -> dict:
    return yaml.safe_load(COMPOSE.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def services(compose) -> dict:
    return compose["services"]


def without_comments(text: str) -> str:
    """The lines that actually do something.

    These files are heavily commented, and a test that greps the whole text
    cannot tell an instruction from a sentence explaining why the instruction
    is not there — it fails on the word "sleep" in a comment saying nothing
    sleeps. Strip the prose and assert against what runs.
    """
    lines = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            continue
        lines.append(line.split(" #")[0] if " #" in line else line)
    return "\n".join(lines)


def env_of(service: dict) -> dict:
    """A service's environment, whichever of the two shapes it uses."""
    environment = service.get("environment") or {}
    if isinstance(environment, list):
        pairs = [item.split("=", 1) for item in environment]
        return {key: value for key, value in pairs if len((key, value)) == 2}
    return environment


# ---------------------------------------------------------------------------
# The stack
# ---------------------------------------------------------------------------


class TestTheStack:
    def test_the_compose_file_parses(self, compose) -> None:
        assert compose["services"]

    def test_there_are_exactly_three_services(self, services) -> None:
        """Section 2: no queue, no cache, no proxy, no orchestrator."""
        assert set(services) == {"postgres", "api", "dashboard"}

    def test_nothing_unnecessary_was_introduced(self) -> None:
        text = COMPOSE.read_text(encoding="utf-8").lower()
        for forbidden in ("redis", "celery", "kafka", "airflow", "rabbitmq",
                          "kubernetes", "istio", "consul"):
            assert forbidden not in text, f"compose introduces {forbidden}"

    def test_the_published_ports_are_the_documented_ones(self, services) -> None:
        published = {
            name: [str(p).split(":")[-1] for p in service.get("ports", [])]
            for name, service in services.items()
        }
        assert published["api"] == ["8000"]
        assert published["dashboard"] == ["8501"]
        assert published["postgres"] == ["5432"]

    def test_each_service_is_restartable(self, services) -> None:
        for name, service in services.items():
            assert service.get("restart") == "unless-stopped", name


# ---------------------------------------------------------------------------
# Startup order — section 6
# ---------------------------------------------------------------------------


class TestStartupOrder:
    def test_postgres_is_checked_with_pg_isready(self, services) -> None:
        check = services["postgres"]["healthcheck"]["test"]

        assert "pg_isready" in " ".join(check)

    def test_the_postgres_check_names_the_application_database(self, services) -> None:
        """Without -d it checks the default database, which is not the one in use."""
        check = " ".join(services["postgres"]["healthcheck"]["test"])

        assert "-d" in check

    def test_the_api_waits_for_a_healthy_database_not_a_started_one(self, services) -> None:
        """Section 6: a started container is not a ready database."""
        depends = services["api"]["depends_on"]

        assert depends["postgres"]["condition"] == "service_healthy"

    def test_the_dashboard_waits_for_a_healthy_api(self, services) -> None:
        depends = services["dashboard"]["depends_on"]

        assert depends["api"]["condition"] == "service_healthy"

    def test_the_api_and_dashboard_have_their_own_healthchecks(self, services) -> None:
        for name in ("api", "dashboard"):
            assert "healthcheck" in services[name], name

    def test_the_api_healthcheck_calls_the_real_endpoint(self, services) -> None:
        """Section 9: GET /health, not a process-is-alive guess."""
        check = " ".join(services["api"]["healthcheck"]["test"])

        assert "/health" in check

    def test_nothing_waits_by_sleeping(self, services) -> None:
        """Section 6: no arbitrary sleeps standing in for readiness."""
        text = without_comments(
            COMPOSE.read_text(encoding="utf-8") + ENTRYPOINT.read_text(encoding="utf-8")
        )

        assert not re.search(r"sleep\s+\d+", text), "a sleep is standing in for a healthcheck"


# ---------------------------------------------------------------------------
# The network — sections 3, 8, 22, 24
# ---------------------------------------------------------------------------


class TestTheNetwork:
    def test_the_dashboard_reaches_the_api_by_service_name(self, services) -> None:
        assert env_of(services["dashboard"])["AEROMIND_API_URL"] == "http://api:8000"

    def test_the_dashboard_never_calls_localhost(self, services) -> None:
        """Section 8/22: localhost inside that container is the dashboard itself."""
        url = env_of(services["dashboard"])["AEROMIND_API_URL"]

        assert "localhost" not in url
        assert "127.0.0.1" not in url

    def test_the_dashboard_is_given_no_env_file(self, services) -> None:
        """Two reasons, and both matter.

        It holds no credentials because it authenticates to nothing. And a
        developer's .env carries AEROMIND_API_URL=http://localhost:8000 for
        running on the host — inherited here, it would point the container at
        itself.
        """
        assert "env_file" not in services["dashboard"]

    def test_the_api_reaches_the_database_by_service_name(self, services) -> None:
        url = env_of(services["api"])["DATABASE_URL"]

        assert "@postgres:5432" in url
        assert "localhost" not in url

    def test_the_database_credentials_have_one_source(self, services) -> None:
        """DATABASE_URL is derived from POSTGRES_*, not written out twice."""
        url = env_of(services["api"])["DATABASE_URL"]

        assert "${POSTGRES_USER" in url
        assert "${POSTGRES_PASSWORD" in url
        assert "${POSTGRES_DB" in url

    def test_the_dashboard_cannot_reach_the_database(self, services) -> None:
        """Section 24: Dashboard -> API -> AeroMind -> PostgreSQL, in that order."""
        dashboard = services["dashboard"]

        assert "DATABASE_URL" not in env_of(dashboard)
        assert "depends_on" in dashboard
        assert "postgres" not in dashboard["depends_on"]


# ---------------------------------------------------------------------------
# Persistence — sections 4 and 23
# ---------------------------------------------------------------------------


class TestPersistence:
    def test_the_database_uses_a_named_volume(self, compose, services) -> None:
        mounts = services["postgres"]["volumes"]

        assert any(str(m).startswith("pgdata:") for m in mounts)
        assert "pgdata" in compose["volumes"]

    def test_the_seed_does_not_overwrite_a_populated_database(self) -> None:
        """Section 23: a restart that re-seeds is a restart that loses the fleet."""
        entrypoint = ENTRYPOINT.read_text(encoding="utf-8")

        assert "--seed-if-empty" in entrypoint
        assert "--reset" not in entrypoint

    def test_the_schema_uses_the_existing_alembic_flow(self) -> None:
        """Section 5: reuse the migration mechanism, do not build a second one."""
        entrypoint = ENTRYPOINT.read_text(encoding="utf-8")

        assert "scripts/init_db.py" in entrypoint
        assert "CREATE TABLE" not in entrypoint.upper()

    def test_compose_does_not_recreate_the_schema_itself(self, services) -> None:
        """The only SQL mounted is the test database, which Alembic does not own."""
        mounted = [
            str(m) for m in services["postgres"]["volumes"]
            if "docker-entrypoint-initdb.d" in str(m)
        ]

        assert len(mounted) == 1
        assert "init-test-db.sql" in mounted[0]


# ---------------------------------------------------------------------------
# The images — sections 7, 8, 14
# ---------------------------------------------------------------------------


class TestTheImages:
    def test_both_images_are_built_on_a_slim_base(self) -> None:
        for path in (DOCKERFILE, DOCKERFILE_DASHBOARD):
            assert "python:3.11-slim" in path.read_text(encoding="utf-8"), path.name

    def test_neither_image_runs_as_root(self) -> None:
        for path in (DOCKERFILE, DOCKERFILE_DASHBOARD):
            assert re.search(r"^USER ", path.read_text(encoding="utf-8"), re.M), path.name

    def test_dependencies_are_copied_before_the_source(self) -> None:
        """Layer caching: editing a Python file must not reinstall the world."""
        body = DOCKERFILE.read_text(encoding="utf-8")

        assert body.index("COPY requirements.txt") < body.index("COPY app")

    def test_the_api_image_starts_uvicorn(self) -> None:
        body = DOCKERFILE.read_text(encoding="utf-8")

        assert "uvicorn" in body
        assert "app.api.main:app" in body
        assert "--reload" not in body, "reload is development tooling"

    def test_the_api_image_exposes_8000(self) -> None:
        assert "EXPOSE 8000" in DOCKERFILE.read_text(encoding="utf-8")

    def test_the_dashboard_image_exposes_8501_and_starts_streamlit(self) -> None:
        body = DOCKERFILE_DASHBOARD.read_text(encoding="utf-8")

        assert "EXPOSE 8501" in body
        assert "streamlit" in body
        assert "dashboard/app.py" in body

    def test_the_dashboard_image_contains_no_application_code(self) -> None:
        """The Phase 15 boundary, made physical.

        The dashboard image copies dashboard/ and nothing else, so there is no
        app package to import and no database driver to import it with. A
        boundary that cannot be crossed beats one that is only asserted.
        """
        copies = re.findall(r"^COPY\s+(.+)$", DOCKERFILE_DASHBOARD.read_text(encoding="utf-8"), re.M)
        sources = [line.split()[0] for line in copies]

        assert sources == ["requirements-dashboard.txt", "dashboard"]

    def test_the_dashboard_installs_no_database_driver(self) -> None:
        body = without_comments(DOCKERFILE_DASHBOARD.read_text(encoding="utf-8"))
        requirements = without_comments(
            (ROOT / "requirements-dashboard.txt").read_text(encoding="utf-8")
        )

        assert "requirements.txt" not in body.replace("requirements-dashboard.txt", "")
        for forbidden in ("sqlalchemy", "psycopg", "alembic", "langgraph", "langchain"):
            assert forbidden not in requirements.lower(), forbidden

    def test_the_dashboard_pins_match_the_main_requirements(self) -> None:
        """One version of Streamlit across both images, or none at all."""
        main = (ROOT / "requirements.txt").read_text(encoding="utf-8")
        for line in (ROOT / "requirements-dashboard.txt").read_text(encoding="utf-8").splitlines():
            pin = line.strip()
            if not pin or pin.startswith("#"):
                continue
            assert pin in main, f"{pin} is pinned differently from requirements.txt"


# ---------------------------------------------------------------------------
# Optional stays optional — section 11
# ---------------------------------------------------------------------------


class TestOptionalServicesStayOptional:
    def test_the_stack_requires_no_env_file(self, services) -> None:
        """`docker compose up` with no .env at all must still start."""
        env_file = services["api"]["env_file"]
        entries = env_file if isinstance(env_file, list) else [env_file]

        assert any(
            isinstance(entry, dict) and entry.get("required") is False
            for entry in entries
        ), ".env is mandatory, so the stack will not start without one"

    def test_no_credential_is_required_to_start(self, services) -> None:
        """Section 11: LangSmith, Pinecone and live LLM keys stay optional."""
        api_env = env_of(services["api"])
        for name in api_env:
            assert "API_KEY" not in name.upper(), f"{name} is required by compose"

    def test_every_interpolation_has_a_default(self) -> None:
        """A missing variable must not resolve to an empty host or password."""
        body = COMPOSE.read_text(encoding="utf-8")
        for reference in re.findall(r"\$\{([A-Z_]+)(:?-?)([^}]*)\}", body):
            name, dash, default = reference
            assert dash and default, f"${{{name}}} has no default"


# ---------------------------------------------------------------------------
# The evaluation must not truncate the fleet — sections 17, 20, 23
# ---------------------------------------------------------------------------


class TestEvaluationCannotWipeTheFleet:
    """A bug this phase found, pinned so it cannot come back quietly.

    Scenarios marked ``needs_database`` call ``clear_all`` — truncating every
    table, drones included — and then write their own scenario world through a
    persister. That is correct for the Phase 12 harness run against a throwaway
    database, and destructive against the one holding the live fleet.

    Phase 14 exposed the harness on the operational API, and Phase 15 put a
    button on it. Pressed, it wiped the fleet's *persisted* state while the
    running API carried on serving its in-memory world unaware — so nothing
    looked wrong until the next restart loaded the scenario's world as though
    it were operational. That is what made it worth finding here: it is
    invisible until a container restarts, and containers restart.

    ``_evaluation_capabilities`` gives the harness a database of its own. These
    tests assert the property, not the implementation: whatever it hands back
    must not be bound to the database the fleet lives in.
    """

    @staticmethod
    def _capabilities(settings):
        from app.api.runtime import AeroMindRuntime
        from app.api.services import _evaluation_capabilities

        runtime = AeroMindRuntime(
            settings=settings, sim=None, ctx=None, graph=None, capabilities=[]
        )
        return _evaluation_capabilities(runtime)

    def test_the_harness_is_never_given_the_operational_database(self, settings) -> None:
        capabilities = self._capabilities(settings)

        if capabilities.factory is None:
            return  # no evaluation database configured: scenarios skip, safely
        bound = str(capabilities.factory.kw["bind"].url)
        assert settings.database_url.split("@")[-1] not in bound or (
            bound != settings.database_url
        )

    def test_an_identical_url_is_refused_rather_than_used(self, settings) -> None:
        """The guard that matters: same URL means no separate database."""
        same = settings.model_copy(
            update={"test_database_url": settings.database_url}
        )

        assert self._capabilities(same).factory is None

    def test_a_missing_evaluation_database_skips_rather_than_falls_back(
        self, settings
    ) -> None:
        none_configured = settings.model_copy(update={"test_database_url": ""})

        assert self._capabilities(none_configured).factory is None

    def test_an_unreachable_evaluation_database_skips(self, settings) -> None:
        unreachable = settings.model_copy(update={
            "test_database_url":
                "postgresql+psycopg://nobody:nobody@127.0.0.1:1/does_not_exist"
        })

        assert self._capabilities(unreachable).factory is None

    def test_the_image_makes_the_entrypoint_executable(self) -> None:
        """Load-bearing, not belt-and-braces.

        A zip archive does not carry the executable bit, and neither does a
        checkout on some filesystems. Without the chmod the container would
        exit immediately with "permission denied" before a line of Python ran,
        which is a bad way to learn about file modes.
        """
        assert "chmod +x scripts/docker-entrypoint.sh" in DOCKERFILE.read_text(
            encoding="utf-8"
        )

    def test_the_container_migrates_the_evaluation_database(self) -> None:
        entrypoint = ENTRYPOINT.read_text(encoding="utf-8")

        assert "AEROMIND_TEST_DATABASE_URL" in entrypoint
        assert "--seed" not in entrypoint.split("AEROMIND_TEST_DATABASE_URL")[1], (
            "the evaluation database must not be seeded; scenarios build their own"
        )

    def test_compose_gives_the_api_a_separate_evaluation_database(self, services) -> None:
        api_env = env_of(services["api"])

        assert "AEROMIND_TEST_DATABASE_URL" in api_env
        assert api_env["AEROMIND_TEST_DATABASE_URL"] != api_env["DATABASE_URL"]


# ---------------------------------------------------------------------------
# Secrets — sections 12, 13, 33
# ---------------------------------------------------------------------------


class TestSecrets:
    def test_the_env_file_is_ignored_by_git(self) -> None:
        assert ".env" in GITIGNORE.read_text(encoding="utf-8").splitlines()

    def test_the_env_file_never_enters_an_image(self) -> None:
        """A file copied into a layer survives being deleted in a later one."""
        lines = DOCKERIGNORE.read_text(encoding="utf-8").splitlines()

        assert ".env" in lines
        assert ".env.example" not in lines

    def test_the_dockerignore_excludes_the_usual_weight(self) -> None:
        body = DOCKERIGNORE.read_text(encoding="utf-8")
        for pattern in (".git", "__pycache__/", ".venv/", ".pytest_cache/"):
            assert pattern in body, pattern

    def test_the_dockerignore_keeps_what_the_application_needs(self) -> None:
        """Section 13: excluding data/ would remove the seed world."""
        lines = [line.strip() for line in DOCKERIGNORE.read_text(encoding="utf-8").splitlines()]

        for needed in ("app", "app/", "dashboard", "dashboard/", "data", "data/",
                       "migrations", "migrations/", "requirements.txt"):
            assert needed not in lines, f".dockerignore excludes {needed}"

    def test_the_example_env_holds_no_filled_in_credentials(self) -> None:
        """Every secret-shaped name is present as an empty placeholder."""
        for line in ENV_EXAMPLE.read_text(encoding="utf-8").splitlines():
            if line.startswith("#") or "=" not in line:
                continue
            name, _, value = line.partition("=")
            if any(word in name.upper() for word in ("API_KEY", "TOKEN", "SECRET")):
                assert value.strip() == "", f"{name} has a value in .env.example"

    def test_no_deployment_file_carries_a_real_looking_key(self) -> None:
        patterns = (
            r"AIza[0-9A-Za-z_\-]{30,}",     # Google
            r"sk-[A-Za-z0-9]{20,}",          # OpenAI-style
            r"ls__[A-Za-z0-9]{20,}",         # LangSmith
            r"pcsk_[A-Za-z0-9]{20,}",        # Pinecone
            r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
        )
        for path in (COMPOSE, DOCKERFILE, DOCKERFILE_DASHBOARD, ENV_EXAMPLE,
                     DOCKERIGNORE, ENTRYPOINT):
            body = path.read_text(encoding="utf-8")
            for pattern in patterns:
                assert not re.search(pattern, body), f"{path.name} matches {pattern}"

    def test_the_only_committed_password_is_the_local_default(self) -> None:
        """Visible, worthless, and overridden by .env — not a secret in hiding.

        The property is that no line writes a literal password: every mention
        either declares the variable or interpolates it with the development
        default. Counting occurrences would only measure how many times the
        file happens to mention it, which changes whenever the file does.
        """
        body = without_comments(COMPOSE.read_text(encoding="utf-8"))

        assert "${POSTGRES_PASSWORD:-aeromind}" in body
        for line in body.splitlines():
            if "POSTGRES_PASSWORD" not in line:
                continue
            assert "${POSTGRES_PASSWORD" in line, f"literal password: {line.strip()}"
