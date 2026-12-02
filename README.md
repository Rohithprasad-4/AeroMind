# AeroMind

**Agentic AI for autonomous drone operations.** Simulation-based. The drone is
fake; the agentic architecture is the engineering.

When something goes wrong during a drone mission, AeroMind works out what
happened, what it means for the mission, which resources can help, what to do
about it, whether that action is safe, and then executes it through controlled
tools — recovering the mission rather than restarting it.

**In short:** a LangGraph workflow in which specialised agents (perception,
mission, resource, decision, maintenance) interpret an incident, a
deterministic safety engine approves or refuses every proposed action, and
controlled tools execute it against a simulated fleet. Memory (PostgreSQL),
retrieval (Pinecone-compatible RAG) and optional vision sit around that core,
exposed through a FastAPI backend and a Streamlit dashboard, with a 45-scenario
evaluation harness.

### Run it offline in 2 minutes (no keys, no database)

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest -m "not db and not integration"                 # offline tests; DB and live-API tests are excluded
python scripts/phase1_demo.py                          # the flagship battery-recovery scenario
```

Results observed when this was prepared: 959 tests pass with no database (150
database-backed tests skip), and the 36 evaluation scenarios that run offline
all pass with 0 safety violations. With PostgreSQL 16 reachable: 1102 pass,
7 skipped, and all 45 scenarios pass.

For the full stack (PostgreSQL, API and dashboard) use Docker Compose; see
[Phase 16 — Containerised deployment](#phase-16--containerised-deployment).

### Limitations

- The drone and the flight environment are **simulated**. No physical drone is
  controlled.
- The live Gemini (LLM, vision and embeddings), Pinecone and LangSmith paths
  need **your own API keys**. Without keys everything runs on the deterministic
  offline paths (fake providers, local hashing embeddings, in-memory index).
- The evaluation scenarios are **self-written** by the author, so the
  evaluation results show internal consistency, not performance on independent
  or real-world incidents.
- Gemini model names change. The defaults in `.env.example` were checked against
  Google's deprecations and embeddings pages on 2 December 2026; check
  <https://ai.google.dev/gemini-api/docs/deprecations> again before using live keys.

---

## What is in this repository right now

**All sixteen phases are implemented and tested.**

Built incrementally, each phase running before the next was started. Nothing
is stubbed and nothing is mocked to look finished.

**The drone and flight environment are simulated; the agentic decision,
safety, recovery and evaluation architecture is real.** No physical drone is
controlled, and none could be: the tools act on a deterministic simulator, and
that is the point — it makes every incident reproducible and every safety
refusal checkable.

| Area | Status |
|---|---|
| **Phase 1** — domain models (`app/simulator/models.py`) | **Working** |
| **Phase 1** — deterministic simulator (`app/simulator/simulator.py`) | **Working** |
| **Phase 1** — incident generation (`app/simulator/events.py`) | **Working** |
| **Phase 1** — world seeding (`app/simulator/seed.py`, `data/world_seed.json`) | **Working** |
| **Phase 2** — ORM models and schema (`app/memory/orm.py`) | **Working** |
| **Phase 2** — repositories and unit of work (`app/memory/`) | **Working** |
| **Phase 2** — simulator write-through and reload (`app/memory/persistence.py`) | **Working** |
| **Phase 2** — Alembic migrations (`migrations/`) | **Working** |
| **Phase 3** — typed graph state and agent contracts (`app/graph/state.py`) | **Working** |
| **Phase 3** — deterministic nodes and candidate scoring (`app/graph/nodes.py`) | **Working** |
| **Phase 3** — parallel branch, fan-in, checkpointer (`app/graph/workflow.py`) | **Working** |
| **Phase 4** — LLM provider abstraction (`app/llm/`) | **Working** |
| **Phase 4** — real state as prompt payloads (`app/graph/facts.py`) | **Working** |
| **Phase 4** — perception, mission and resource agents (`app/agents/`) | **Working** |
| **Phase 5** — decision agent (`app/agents/decision.py`) | **Working** |
| **Phase 6** — safety engine and named checks (`app/safety/`) | **Working** |
| **Phase 6** — approval tokens (`app/safety/approval.py`) | **Working** |
| **Phase 6** — controlled tools (`app/tools/`) | **Working** |
| **Phase 6** — safety/tool nodes and human-in-the-loop (`app/graph/`) | **Working** |
| **Phase 7** — recovery planning and replacement selection (`app/recovery/`) | **Working** |
| **Phase 7** — recovery orchestration and timeline (`app/recovery/`) | **Working** |
| **Phase 7** — planner and recovery nodes (`app/graph/`) | **Working** |
| **Phase 8** — document loading and chunking (`app/rag/documents_loader.py`) | **Working** |
| **Phase 8** — embedding and vector-store interfaces (`app/rag/`) | **Working** |
| **Phase 8** — ingestion pipeline and retriever (`app/rag/`) | **Working** |
| **Phase 8** — knowledge node and decision integration (`app/graph/`) | **Working** |
| Operational knowledge base (`app/rag/documents/`) | **Indexed and retrievable** |
| **Phase 9** — incident memory table and repository (`app/memory/`) | **Working** |
| **Phase 9** — outcome journal and structured recall (`app/memory/`) | **Working** |
| **Phase 9** — memory node and decision integration (`app/graph/`) | **Working** |
| **Phase 10** — event-driven frame selection (`app/vision/frames.py`) | **Working** |
| **Phase 10** — vision provider and fakes (`app/vision/`) | **Working** |
| **Phase 10** — visual analyst and perception integration (`app/vision/`, `app/agents/`) | **Working** |
| **Phase 11** — reliability signals and deterministic policy (`app/maintenance/`) | **Working** |
| **Phase 11** — periodic review and fleet constraint (`app/maintenance/`) | **Working** |
| **Phase 11** — maintenance agent, explanation only (`app/agents/maintenance.py`) | **Working** |
| **Phase 12** — scenario catalogue and expectations (`app/evaluation/scenarios.py`) | **Working** |
| **Phase 12** — scenario runner and outcome capture (`app/evaluation/runner.py`) | **Working** |
| **Phase 12** — grading, metrics and aggregation (`app/evaluation/evaluator.py`) | **Working** |
| Tests — 1102 passed, 7 skipped with PostgreSQL 16 reachable; 959 passed, 150 skipped without a database (the skips are the database-backed tests; see "Running the tests") | **Working** |
| Demo scripts for all eleven incident phases | **Working** |
| Evaluation — 45 scenarios, run with `python -m app.evaluation` | **Working** |
| **Phase 13** — structured logging and correlation (`app/observability/`) | **Working** |
| **Phase 13** — per-node event fields and redaction (`app/observability/`) | **Working** |
| **Phase 13** — optional LangSmith tracing (`app/observability/tracing.py`) | **Working** |
| **Phase 14** — FastAPI app, routers and schemas (`app/api/`) | **Working** |
| **Phase 14** — thin service layer over the existing workflow (`app/api/services.py`) | **Working** |
| **Phase 14** — 13 endpoints, OpenAPI at `/docs` | **Working** |
| **Phase 15** — Streamlit + Plotly dashboard (`dashboard/`) | **Working** |
| **Phase 15** — API client, transforms and charts, boundary enforced by tests | **Working** |
| **Phase 16** — containerised stack (`Dockerfile`, `Dockerfile.dashboard`, `docker-compose.yml`) | **Working** |
| **Phase 16** — schema and seeding on container start (`scripts/docker-entrypoint.sh`) | **Working** |

Nothing here fabricates a result. No mocked LLM output, no invented test
numbers, no placeholder API keys, and the Phase 2 tests talk to a real
PostgreSQL or skip with a reason — they never pass without one. The Phase 4
and 5 tests use fake providers and **never call a paid API**; the optional
live-API tests skip unless a key is present. The safety engine in Phase 6 calls
no model at all, and the Phase 8 RAG tests run the real ingestion and retrieval
pipeline against a local index — no Pinecone account, no embedding API, no
network.

---

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                   # no secrets needed yet
```

**Phase 1** — no database, no API keys, no network:

```bash
pytest -m phase1
python scripts/phase1_demo.py                          # the flagship scenario, by hand
```

**Phase 2** — needs PostgreSQL:

```bash
docker compose up -d postgres                          # postgres:16, port 5432
python scripts/init_db.py --seed                       # migrate, then load the fleet

pytest
python scripts/phase2_demo.py                          # persisted recovery, then a restart
```

**Phase 3** — no database, no API keys:

```bash
pytest -m phase3
python scripts/phase3_demo.py                          # one incident through the graph
```

**Phases 4 and 5** — agents; a key is optional:

```bash
pytest -m phase4                                       # all with fake providers
pytest -m phase5                                       # all with fake providers

python scripts/phase4_demo.py --fake                   # the three analyses
python scripts/phase5_demo.py --fake                   # analyses + decision, nothing executed
python scripts/phase5_demo.py                          # uses LLM_API_KEY if it is set
python scripts/phase5_demo.py --deterministic          # the rule-based baseline
```

**Phase 6** — safety, tools and HITL; no database, no API keys:

```bash
pytest -m phase6
python scripts/phase6_demo.py                          # approved / rejected / escalated
```

**Phase 7** — mission recovery and handover; no database, no API keys:

```bash
pytest -m phase7
python scripts/phase7_demo.py                          # D1 fails at 70%, D2 finishes it
```

**Phase 8** — operational knowledge retrieval; no credentials, no network:

```bash
pytest -m phase8
python -m app.rag.ingest --dry-run                     # the pipeline, nothing written
python scripts/phase8_demo.py                          # index, retrieve, decide

# against a real index, once PINECONE_API_KEY and an embedding key are set:
python -m app.rag.ingest
```

**Phase 9** — persistent incident memory; needs PostgreSQL, no API keys:

```bash
pytest -m phase9
python scripts/phase9_demo.py                          # the same fault, twice
```

**Phase 10** — selective visual perception; no credentials, no network:

```bash
pytest -m phase10
python scripts/phase10_demo.py                         # when it looks, and when it does not
```

**Phase 11** — fleet maintenance; needs PostgreSQL, no API keys:

```bash
pytest -m phase11
python scripts/phase11_demo.py                         # the fault that repeats
```

**Phase 12** — the evaluation suite; no key, no network:

```bash
python -m app.evaluation                               # 45 scenarios (9 need PostgreSQL)
python -m app.evaluation --category recovery           # one category
python -m app.evaluation --json                        # machine-readable too
pytest -m phase12
```

**Phase 13** — observability; no key, no network:

```bash
pytest -m phase13
python -m app.evaluation --verbose                     # structured logs, text
python -m app.evaluation --verbose --log-format json   # structured logs, JSON
```

**Phase 14** — the HTTP API; no credentials:

```bash
pytest -m phase14
uvicorn app.api.main:app --reload                      # then open /docs
```

Requires Python 3.11+. Without a reachable database the Phase 2 tests skip with
a reason rather than fail or fake a pass, so `pytest` is still useful offline.

---

## The demo, and why it is the point

`scripts/phase1_demo.py` walks the battery-recovery scenario from the original
design brief through the simulator by hand. Abridged output:

```
4. Where can D1 actually get to?
  Battery 28.0%, reserve 15%, 4% per km

  MD-01  no         3.32 km costs 14.3% but only 28.0% is available;
                    short by 1.3% against a 15.0% reserve.
  SL-01  REACHABLE  2.01 km costs 11.0%; arrives with 17.0% against a 15.0% reserve.
  SL-02  no         3.09 km costs 14.9% but only 28.0% is available;
                    short by 1.9% against a 15.0% reserve.
  SL-03  no         Site SL-03 is not usable (operational=OFFLINE, safety=APPROVED).
  SL-04  no         Site SL-04 is not usable (operational=OPERATIONAL, safety=RESTRICTED).
```

D1 is at **28%** — comfortably above the 20% "critical" line — and still cannot
get home. A system built on `battery < 20% → land` sees nothing wrong here, and
by the time it did, the aircraft would be short by more than it is now.

That gap is the argument for the whole design. Feasibility is
`distance × cost + approach + reserve` against what is actually in the pack, and
it lives in `Drone.can_reach` where the safety engine, the resource agent and
the evaluation harness all call the same implementation.

The rest of the demo saves a checkpoint (`ZONE_B_GRID_14`), diverts D1 to the
one reachable pad, hands the remaining 60% to a capability-matched replacement,
resumes **from 40% rather than zero**, completes the mission, then recharges D1
and flies it home.

Every decision in that script is currently made by an `if` statement. Replacing
each one with a real component is, in order, Phases 4 through 7. The script is
the target the agents have to hit.

---

## How the simulator and PostgreSQL fit together

```
  simulator mutates state
          │
          │  _emit("drone_changed", drone=…)      <- one additive hook
          ▼
   StatePersister  (a listener)
          │
    ┌─────┴─────────────────────┐
    │                           │
 write-through              batch()
 one small transaction      one transaction for the
 per change                 whole handover
    │                           │
    └─────────┬─────────────────┘
              ▼
        UnitOfWork  ──▶  repositories  ──▶  PostgreSQL
                                              │
                                   load_world()│  after a restart
                                              ▼
                                       a rebuilt simulator
```

The simulator remains the authority on *how* state may change — the transition
tables, the refusal to hand over without a checkpoint. PostgreSQL is the record
of what it changed to, and the thing a restart reads to carry on.

Landing sites are the exception, and load from `data/world_seed.json`: they are
infrastructure, not state.

---

## How the workflow runs (Phase 3)

```
           incident
              │
   START ──┬──▶ perception_agent ──┐      "what happened?"
           ├──▶ mission_agent ─────┼──▶ decision_agent ──▶ END
           └──▶ resource_agent ────┘      "what should we do?"
              ▲                  ▲
        one superstep       runs once, after all three
```

Three edges out of `START` fan out; three edges into `decision_agent` fan back
in. LangGraph runs the decision **once** after all three complete, not once per
incoming edge — a test pins that down, because it is the property that would
break silently if someone added a conditional edge inside the branch.

Nothing between the nodes is prose. Each writes one typed field of
`AeroMindState`, and the decision reads all three. Later phases extend this
graph rather than replacing it: `recovery` after the tool node (Phase 7), `rag`
and `memory` into the branch (Phases 8–9).

## What happens after the decision (Phase 6)

```
        decision_agent            an agent proposes
              │
              ▼
        safety_engine             deterministic Python, no model
              │
    ┌─────────┼──────────────────┐
    ▼         ▼                  ▼
 APPROVED  REJECTED       HUMAN_REQUIRED
    │         │                  │
    │         │           human_approval     graph interrupts here
    │         │              │        │
    │         │        approved    declined
    │         │              │        │
    ▼         │              ▼        │
 tool_executor ◀─────────────┘        │
    │         │                       │
    ▼         ▼                       ▼
 simulator   END                     END
```

The simulator is reachable from exactly one node. A rejected or declined action
does not reach it, and a test asserts the world snapshot is unchanged in both
cases.

## How a mission is recovered (Phase 7)

A handover is one word and four operations. Phase 7 turns it into a sequence
and sends every part of that sequence back through the gate above:

```
  incident
     │
  decision_agent           "hand M001 over to another drone"
     │
  recovery_planner         mission still ACTIVE, so a plan is needed
     │                     1 pause + checkpoint
     │                     2 reassign
     │                     3 resume from the checkpoint
     │                     4 land the failed drone   (non-blocking)
     ▼
  safety_engine ──▶ tool_executor ──▶ recovery ──┐
     ▲                                           │
     └───────────── next step ───────────────────┘
                                                 │
                                          recovery result
```

**The mission does not restart from the beginning.** The checkpoint is saved in
the same authorised call that stops the mission, the handover inherits it, and
the replacement resumes at the progress it recorded. A mission 70% flown is
still 70% flown when another drone picks it up — a test asserts exactly that,
and it is the reason the whole phase exists.

Recovery is workflow logic, not an agent: no model is called anywhere in
`app/recovery/`, and the orchestrator never touches the simulator. What it
produces is proposals, which the same deterministic engine rules on.

## Where knowledge comes from (Phase 8)

Four stores, four jobs, and keeping them apart is the whole design:

| | holds | answers |
|---|---|---|
| **PostgreSQL / simulator** | live operational state | what the battery *is*, which drones are free, where the mission got to |
| **Pinecone** | operational knowledge | what the procedures *say* about a situation like this |
| **LLM** | neither — it reasons over both | what to propose |
| **Safety engine** | neither | whether that proposal may happen |

```
  app/rag/documents/*.md      six SOPs, already in the repository
          │
     load + chunk             on the documents' own ## headings
          │
      embed                   EMBEDDING_PROVIDER
          │
      Pinecone                one index, one namespace, deterministic ids
          │
   ┌──────┴───────┐
   │  retrieval   │           query built from the incident and live state
   └──────┬───────┘
          │  top-k above the relevance threshold, each with its source
          ▼
  knowledge_base ──▶ decision_agent ──▶ safety_engine ──▶ tool
```

The knowledge node sits in the parallel branch beside the three analyses, so
retrieval overlaps with them instead of adding its latency in front of the
decision. There is no edge from it to anything but the decision — a retrieved
passage cannot reach a tool, and the Phase 6 boundary is exactly where it was.

## What the system remembers (Phase 9)

PostgreSQL now holds two different things, and the difference matters:

| | holds | answers |
|---|---|---|
| **PostgreSQL — live tables** | current state | what the battery *is*, which drones are free |
| **PostgreSQL — `incident_memory`** | past events | how a comparable incident *ended* |
| **Pinecone** | operational knowledge | what the procedures *say* |
| **LLM** | none of it — it reasons over all three | what to propose |
| **Safety engine** | none of it | whether that proposal may happen |

```
  incident concluded
        │
   journal: proposed / executed / outcome      three columns, never one
        │
   incident_memory        one row per incident, keyed by incident id
        │
   ┌────┴─────┐
   │  recall  │   same drone + same type first, then same type
   └────┬─────┘
        │  top-k, most recent first, each tagged with why it matched
        ▼
  memory_recall ──▶ decision_agent ──▶ safety_engine ──▶ tool
```

## When the system looks (Phase 10)

A vision model is the slowest and costliest thing in the pipeline, and for most
incidents it has nothing to add: a battery at 18% is a number, and no
photograph of the airframe changes what that number means. So sight is
event-driven, and the gate is a set membership rather than a judgement:

```
  incident
     │
  requires_visual_analysis()      UNUSUAL_ACTIVITY, OBSTACLE_DETECTED,
     │                            EQUIPMENT_DAMAGE — or a frame the camera
     ├── no ──▶ nothing at all    attached itself
     │
  select_frame()                  one frame, deterministic
     │
    VLM ──▶ VisualObservation     objects, scene, confidence, uncertainty
     │
  perception_agent ──▶ decision_agent ──▶ safety_engine ──▶ tool
```

**The VLM observes, the perception agent interprets, the decision agent
decides, the safety engine authorises.** The observation schema has no field
for a severity, a drone or an action, so a model that writes "dispatch two
drones" has written a sentence in a string — a test scripts exactly that and
asserts nothing is dispatched.

Uncertainty is a required field, not an optional one. A model asked only what
it sees will describe a shadow as a person; making it say what the image does
*not* establish is what keeps "possible person-like shape at dusk" from
becoming "intruder confirmed", and the perception agent is instructed to carry
that ambiguity rather than resolve it.

Failure never fabricates. A missing key, a timeout, an unreadable frame or an
answer that will not validate all produce `available=False` with the reason
attached; perception works from telemetry and records that it was blind. There
is no continuous inference here, no video, and nothing is trained — the five
frames in `app/vision/frames/` are fixtures, not a dataset.

Visual findings reach incident memory as a sentence (`visual_summary`), never
as pixels. Image persistence is out of scope: the frame's own path stays on the
incident row for anyone who wants to go and look.

**Historical memory is contextual and never overrides current operational
state or Safety Engine constraints.** There is no path from the memory layer
to the simulator, to a tool, or to the candidate scoring: retrieval returns
rows and nothing else. A precedent saying D3 was a good replacement last month
says nothing about whether D3 is available today — that comes from the fleet,
and a test grounds D3 to prove the decision context follows the fleet rather
than the memory.

---

## Layout

```
aeromind/
├── app/
│   ├── agents/        perception, mission, resource [P4 ✓]; decision       [P5 ✓]
│   ├── llm/           provider, fake                                         [P4 ✓]
│   ├── graph/         state, nodes, workflow [P3 ✓]; facts                  [P4 ✓]
│   ├── simulator/     models, simulator, events, seed                        [P1 ✓]
│   ├── tools/         base, drone_tools, mission_tools, security_tools      [P6 ✓]
│   ├── safety/        engine, checks, actions, approval                      [P6 ✓]
│   ├── recovery/      planner, orchestrator                                  [P7 ✓]
│   ├── rag/           documents_loader, embeddings, store, ingest,
│   │                  retriever, documents/                                 [P8 ✓]
│   ├── vision/        frames, provider, fake, analyst, frames/             [P10 ✓]
│   ├── memory/        orm, mapping, session, repository, persistence [P2 ✓];
│   │                  recall, journal                                       [P9 ✓]
│   ├── evaluation/    scenarios, evaluator                                   [P12]
│   ├── api/           main                                                   [P14]
│   └── config.py                                                             [P1 ✓]
├── migrations/        alembic env + versions/0001_initial_schema.py  [P2 ✓],
│                      versions/0002_incident_memory.py  [P9 ✓],
│                      versions/0003_visual_summary.py                      [P10 ✓]
├── dashboard/app.py                                                          [P14]
├── scripts/           phase{1..10}_demo, init_db, dump_schema             [P1-10 ✓]
├── tests/                                                                   [P1-10 ✓]
├── data/              world_seed.json, schema.sql, init-test-db.sql          [P1,2 ✓]
├── alembic.ini  .env.example  docker-compose.yml  Dockerfile  requirements.txt
```

**Additions to the planned file structure**, and why:

- `app/simulator/seed.py` — world construction, kept out of the simulator so
  Phase 12's scenario variants are modified seeds rather than modified
  simulators.
- `app/llm/` — one provider abstraction, so no agent imports an SDK. Adding a
  second provider later is a new class here, not an edit in three agents.
- `app/graph/facts.py` — turns live state into prompt payloads. Separate
  because "did the agent receive the real fleet state?" should be answerable by
  inspecting a dict, not by reading a prompt string.
- `app/memory/` gained `orm.py`, `mapping.py`, `session.py` and
  `persistence.py` alongside the `repository.py` the original plan names. One
  file holding an ORM layer, a conversion layer, transaction management and the
  simulator bridge would have been the "giant file" the design brief warns against.
- `migrations/` and `alembic.ini` — Alembic owns the schema. `data/schema.sql`
  is now generated from the ORM models (`python scripts/dump_schema.py`) and is
  documentation only.
- `scripts/` — runnable walkthroughs and database chores. Not production code.

`app/rag/documents/*.md` is written ahead of Phase 8 because it is content, not
code — worth reading and arguing with before the RAG work starts.

---

## Design decisions made in Phase 1

Each of these is a question an interviewer can reasonably ask. The code is
written so the answer is short.

**Reachability is calculated, not thresholded.** `Drone.estimate_trip` returns a
`FeasibilityEstimate` carrying the distance, the cost, the reserve, the arrival
margin and a human-readable reason. The safety engine will return verdicts;
this carries the arithmetic behind them, so the dashboard can show *why* an
action was rejected without re-running anything.

**The simulator executes; it does not decide.** `move_drone` runs a trip that
`can_reach` says is impossible, and drains the pack to zero doing it. That
separation is what lets Phase 12 deliberately run an unsafe action and measure
that the safety engine *would* have blocked it. A simulator that refused unsafe
moves would make the safety engine untestable.

**Illegal state transitions raise.** `DRONE_TRANSITIONS` and
`MISSION_TRANSITIONS` are explicit tables; `set_drone_status` refuses anything
not in them and names the alternatives in the error. If the decision layer tries
to launch a landed drone, that is a bug in the decision layer and it should be
loud rather than silently coerced.

**Handover without a checkpoint is refused.** `handover_mission` raises rather
than transferring a mission with no `resume_point`. The failure mode the
recovery design exists to prevent — quietly restarting a mission from zero — is
blocked at the simulator, not just discouraged in a prompt.

**Maintenance bites through one property.** `Drone.is_assignable` returns
`False` for `MAINTENANCE_REQUIRED`, and `available_drones` is the only way to
get candidates. So when the Phase 11 agent flags a drone, the resource agent
stops offering it without needing to know maintenance exists.

**Raw events are crude on purpose.** `events.py` sets severity from a threshold
and confidence from a constant. If that module were clever, the perception
agent would have nothing to improve on and no way to demonstrate its value. The
raw event and its interpretation are separate by design.

**Not everything is an agent.** Safety constraints, state transitions, battery
feasibility, resource conflicts, mission bookkeeping and maintenance thresholds
are ordinary Python. LLMs interpret, reason and decide; deterministic code
constrains and executes. That split is the thesis of the project.

---

## Design decisions made in Phase 2

**The simulator does not know a database exists.** It gained one additive hook
— a listener list and an `_emit` call at each mutation point — and nothing
else. `StatePersister` attaches to that hook and writes through. Detach it and
Phase 1 behaviour is exactly what it was, which is why all the Phase 1 tests
pass unchanged and still run with no database.

**Write-through by default, batched where atomicity matters.** Most changes are
small and independent: a battery drain, a status move. Those commit
individually. A handover is not — interrupt, checkpoint, reassign, record
recovery is one fact — so `persister.batch()` collects the whole sequence into
a single transaction. `test_a_failed_batch_writes_nothing_at_all` proves it by
making the commit fail and asserting the database is untouched.

**One source of truth for the schema.** `app/memory/orm.py` defines the tables;
Alembic generates migrations from it; `data/schema.sql` is generated from it
for reading. Nothing is hand-maintained in two places. The test fixture builds
its schema by running `alembic upgrade head`, so a broken migration fails the
test suite rather than surfacing in a deployment.

**`missions.remaining_work` is a generated column.** The brief lists it as a
field and the domain computes it as `100 - progress`. Storing it as an ordinary
column would let the two disagree after a partial write, so PostgreSQL derives
it — the application never writes to it, and
`test_generated_column_cannot_be_written_to` confirms the database refuses.

**Enums are `VARCHAR` with a `CHECK`, not native PostgreSQL enum types.** Same
validation, but adding a status later is a constraint change rather than an
`ALTER TYPE` — which cannot run inside a transaction and cannot be reversed.

**Landing sites are not persisted.** Docks and pads are surveyed infrastructure
changed by an engineer, not state the fleet mutates. They stay in
`data/world_seed.json` and load from there on boot. The brief lists seven
tables and sites are not among them.

**The integration tests are integration tests.** They talk to a real
PostgreSQL, they commit, and they truncate between cases rather than wrapping
each in a rolled-back transaction — a test that cannot observe a real `COMMIT`
is not testing persistence. With no database reachable they skip with an
explanatory message.

---

## Design decisions made in Phase 3

**Deterministic nodes first, models later.** The graph is wired, tested and
proven with ordinary Python behind every node. Phase 4 swaps in Gemini without
touching the state contract or a single edge. Debugging graph topology and
prompt behaviour at the same time is miserable; this way only one of them is
ever unknown.

**Structured state, never messages.** Every node reads typed fields and writes
one typed field. `PerceptionOutput`, `MissionAnalysis`, `ResourceAnalysis` and
`DecisionOutput` are the same Pydantic models that become Gemini's
structured-output schemas in Phases 4–5 — so the contract is already written
and already tested before any model sees it.

**Reducers only where two nodes write the same key.** `errors` and `trace` are
multi-writer and carry `Annotated[..., operator.add]`. Everything else is
single-writer by construction, which is what makes the parallel fan-out safe
without any merge logic at all.

**The simulator is not in the state.** It reaches nodes through
`WorkflowContext`. A checkpointer has to serialise the state to suspend a run
for human approval in Phase 6, and a live simulator is not serialisable.

**The parallel branch is disciplined, and the decision reconciles it.** None of
the three analysis nodes may read another's output — a test calls each one with
*only* the incident in state to prove it. That means the mission agent reasons
from the raw severity and can call something merely `RECOVERABLE` when
perception has escalated it to `CRITICAL`. The decision node holds all three and
reconciles them; that cross-cutting conclusion is structurally the join point's
job, not a branch's.

**A failing node escalates instead of crashing.** `@traced` contains any
exception into `errors`, leaving that branch's key `None`. The decision node
sees an incomplete picture and returns `ESCALATE_TO_HUMAN` — the right answer to
"one of the three analyses did not come back", and much better than a stack
trace with a drone still airborne.

**Ranking is deterministic and stays that way.** `score_candidate` weighs
endurance 0.35, proximity 0.25, conflict 0.25 and raw battery 0.15, with
capability, availability and reachability as hard gates. "Highest battery wins"
is explicitly disproved by a test where a closer drone with *less* charge is
chosen. When the resource agent becomes an LLM in Phase 4, it will reason about
these numbers rather than invent them.

**Phase 3 proposes; it does not act.** A test snapshots the simulator before
the run and asserts it is byte-identical afterwards. Execution arrives in
Phase 6, behind the safety engine.

---

## Design decisions made in Phase 4

**One provider abstraction, no SDK in any agent.** `LLMProvider` has a single
method and it returns validated Pydantic objects — there is no
`complete(prompt) -> str`. Free text means parsing, parsing means a regex, and
a regex around a model's prose is how an incident severity ends up being
whatever the model felt like writing that day.

**The model is told the state, never asked for it.** `app/graph/facts.py`
builds every prompt payload from the simulator. Separating it out means "did
the agent receive the real fleet state?" is answered by inspecting a dict, not
by reading a prompt string and hoping.

**Verdicts, not outputs.** Each agent's LLM-facing schema holds only the fields
the model is entitled to an opinion about. `MissionVerdict` has *no progress
field at all*, so a model cannot report 70% for a mission the database says is
at 40% — the figures are copied from state and the model judges them. The
existing Phase 3 contracts are composed in code, so `AeroMindState` never
changed and all the Phase 3 tests pass untouched.

**The resource agent ranks; it does not measure.** `score_candidate` computes
every battery level, distance and feasibility verdict. The agent returns a
recommendation and reasoning, and the deterministic candidate list is attached
unchanged. It also may not pick a drone that failed a hard gate — availability,
capability, reachability, or the ability to finish and still recover. Those are
not trade-offs, so they are not the model's to weigh.

**Two failure modes, deliberately different.** No provider configured is a
supported mode: the deterministic Phase 3 analysis runs, stamped
`produced_by="deterministic"`. A *configured* provider that fails is not: the
error goes to `state["errors"]`, the branch's key stays `None`, and the
decision node escalates to a human. An analysis that quietly substitutes itself
for a failed agent is exactly what makes an autonomous system untrustworthy.
`LLM_FALLBACK_TO_DETERMINISTIC` opts out, and stamps the result
`produced_by="deterministic-fallback"` so the substitution stays visible.

**Errors are classified, because agents treat them differently.**
`LLMConfigurationError` (stop asking), `LLMCallError` (transient — retried with
backoff), `LLMResponseError` (the call worked, the answer did not fit, so
retrying the same prompt will not help).

**The agent imports in `nodes.py` are deferred on purpose.** `app.agents`
depends on `app.graph.state` for its contracts; a module-level import the other
way would close the loop. The dependency stays one-directional.

---

## Configuring the LLM

```bash
LLM_PROVIDER=gemini
LLM_MODEL=              # falls back to GEMINI_MODEL
LLM_API_KEY=            # falls back to GEMINI_API_KEY
LLM_TEMPERATURE=0.1
LLM_TIMEOUT_SECONDS=30
LLM_MAX_RETRIES=2
LLM_FALLBACK_TO_DETERMINISTIC=false
```

Leave `LLM_API_KEY` empty and the agents run deterministically. That is a
supported mode, not a degraded one — it is how the test suite and the offline
demos work. No key is ever read from source; a test asserts as much.

In code, the provider is the only switch:

```python
ctx, graph = build_workflow(sim)                 # deterministic
ctx, graph = build_workflow(sim, llm=provider)   # Phase 4 agents
```

Same graph, same edges, same state contract. Only `produced_by` differs.

---

## How the tests mock the LLM

`app/llm/fake.py` has two doubles. `ScriptedProvider` returns answers you
script — as ready-made models, or as dicts that go through real Pydantic
validation, which is how a malformed response is simulated without inventing a
second error path. `FailingProvider` raises whatever you hand it.

Inside the graph, script **by schema** rather than by position: the three
analysis nodes run in one LangGraph superstep and their execution order is not
a contract. Since Phase 5 the graph calls a fourth agent, so a full run needs a
`DecisionVerdict` too.

```python
provider = ScriptedProvider({
    "PerceptionVerdict": PerceptionVerdict(...),
    "MissionVerdict": MissionVerdict(...),
    "ResourceVerdict": ResourceVerdict(...),
    "DecisionVerdict": DecisionVerdict(...),
})
ctx, graph = build_workflow(sim, llm=provider)
```

`ScriptedProvider.calls` records every prompt, which is how the tests verify
the agent was handed real state rather than assuming it.

The optional live-API tests are marked `integration` and skip with a reason
unless a key is configured:

```bash
LLM_API_KEY=... pytest -m integration
```

---

## Design decisions made in Phase 5

**The Decision Agent synthesises; it does not re-analyse.** It receives the
three agents' *conclusions*, not their raw inputs. Severity was perception's
call, remaining work was the mission agent's, viability was the resource
agent's. Asking it to re-derive any of them would duplicate work and invite it
to disagree with a conclusion it was supposed to build on.

**It proposes; it cannot act — by construction, not by policy.** The agent is
handed a dict and returns a Pydantic object. It holds a provider and nothing
else: no simulator, no repository, no tools. A test asserts its instance
attributes are exactly `{"provider"}` and that no simulator mutator name
appears anywhere in the module. Another runs a `REASSIGN_MISSION` proposal end
to end and asserts the world snapshot is byte-identical afterwards.

**Every reference is checked against live state, and a bad one raises.** The
action must be in the available set; a recovery must name the affected drone; a
handover must name a *viable* candidate; a site must exist. A proposal that
fails a check is rejected and the run escalates — it is never quietly repaired,
because silently correcting a model's target is how a handover ends up going to
a drone nobody chose.

**Availability is a feasibility filter, not a decision tree.** `available_actions()`
removes only actions with no valid referent — `REASSIGN_MISSION` with no viable
replacement, `RESUME_MISSION` with no checkpoint. It does **not** remove unwise
options: proposing a return to an unreachable dock is allowed, and a test
asserts it. Judging that is the agent's job; forbidding it is the Phase 6
safety engine's.

**The model has no numeric field to invent.** `DecisionVerdict` carries an
action, some ids, two booleans, a confidence and prose. The resume point is
copied from the mission record — a resume point a model invented would restart
a mission from the wrong place.

**Confidence is capped twice.** `min(evidence_blend, agent_confidence)`: a
decision is no more certain than either the analyses under it or the reasoner's
own conviction. A confident model over shaky evidence does not get to be
confident, and solid evidence does not rescue a hesitant model. Below the HITL
threshold the proposal stands but is flagged for a human — the gate does not
erase the recommendation.

**A failed decision agent escalates.** The error is recorded, and the proposal
becomes `ESCALATE_TO_HUMAN` stamped `produced_by="system-escalation"` — neither
an agent's reasoning nor the deterministic policy's, and a trace should not
imply either. "Ask a human" is the one proposal that is always honest when
nothing could be decided.

**The rule-based policy survives as `deterministic_decision`.** It is the
offline path, the opt-in fallback, and — from Phase 13 — the baseline the
evaluation harness scores the agent against. A policy you can read is worth
keeping even once a model is doing the job.

---

## Design decisions made in Phase 6

**The safety engine calls no model.** It is ordinary Python that looks entities
up in the simulator and does arithmetic. A test asserts the module imports
nothing from `app.llm` and holds no provider. A layer whose job is to catch a
model's mistakes cannot be a model, or the failure modes correlate.

**It re-uses Phase 1's arithmetic rather than restating it.** Reachability is
`Drone.can_reach`, capability matching is `has_capabilities`, dispatchability is
`is_assignable`. A second implementation of the battery formula would eventually
disagree with the first, and the disagreement would be invisible until a drone
was already out of range.

**Rejections carry their arithmetic.** `SafetyResult` is a list of named
`SafetyCheck` results, not a boolean. A rejection reads
`site_is_reachable: D1 -> MD-01: 3.32 km costs 14.3% but only 28.0% is
available; short by 1.3% against a 15.0% reserve.` — which is reviewable by a
human and usable as an evaluation label in Phase 13.

**Approval is a single-use token bound to the arguments.** The engine mints an
`Approval` carrying the action and a SHA-256 fingerprint of the exact argument
dict (`app/safety/approval.py`). `@mutating` consumes it before the tool body
runs and refuses a token that is missing, already spent, for a different action,
or for the same action with altered arguments. Four bypass routes, four tests.
The boundary is structural — a tool called directly from a Python shell still
cannot move a drone.

**One definition of a tool's arguments.** `app/safety/actions.py` maps each
action to its argument names, and both the engine and the tool layer fingerprint
through it. Two definitions would drift, and the failure would look like a
spurious approval mismatch rather than the bug it is.

**A human approval is permission to re-check, not permission to act.** On
resume, the engine re-evaluates against *current* state before the tool runs
(`safety_recheck_after_human_approval`). An operator's "yes" can be minutes old,
and the battery has drained since. No response at all counts as declined.

**Escalation is configurable but conservative.** `SEND_SECURITY_ALERT` requires
a human by default because its effect leaves the system. Low confidence,
`requires_human`, and a `HUMAN_REQUIRED` verdict all route the same way.

**Advisory mode is a real mode.** `build_workflow(..., execute_actions=False)`
runs the full graph through safety and stops before the tool. It is how Phases
3–5's tests still assert nothing moves, and it is what Phase 13 will score
proposals with.

---

## Design decisions made in Phase 7

**Recovery is a sequence of ordinary proposals, not a privileged operation.**
Each step is a full `DecisionOutput` that goes through the same safety engine
and the same tool layer as any other action, with its own single-use approval
bound to its own arguments. `app/recovery/` contains no simulator mutation at
all — a test asserts the modules import nothing from `app.llm` and the
orchestrator returns plans rather than performing them. Giving recovery a
shortcut would have made the Phase 6 boundary decorative.

**Orchestration engages only when a handover cannot be executed as one action.**
The trigger is the safety engine's own `REASSIGNABLE_STATES`, imported rather
than restated, so the two cannot drift. A mission that is already interrupted
is handed over by Phase 6 exactly as before — and a run that is not a recovery
visits no Phase 7 node, has the same edges and produces the same trace it did
in Phase 6. Every one of the 388 earlier tests passes unchanged.

**The checkpoint is saved in the same call that stops the mission.** `pause_mission`
gained an optional `checkpoint_label` that it passes to the simulator's existing
`interrupt_mission`. Saving it as a separate step would leave a window in which
the mission had stopped but its place was not recorded — and a mission
interrupted without a resume point is one the simulator refuses to hand over.
The label is derived from live state (`M001-P70`), never chosen by a model, and
it is fingerprinted into the approval like every other argument.

**The replacement is the Resource Agent's, not a second opinion.** `select_replacement`
reads the candidate list the resource analysis already produced, ranked by a
suitability score that folds in endurance, proximity, mission conflict and
remaining margin. It is emphatically not "the drone with the most battery" — a
test parks a 99% drone far enough away that a 92% drone still wins. The drone
the decision layer named is preferred while it stays viable, and dropped the
moment it does not.

**The failed aircraft is brought down too, and its failure does not undo the
handover.** The last step is a return to the main dock, or to the nearest
reachable pad when the dock is out of range, using `facts.reachable_sites_for`
— the same list the resource agent and the safety engine work from. That step
is marked non-blocking: a drone with nowhere to land is a reason to call a
person, not to unwind a mission recovery that worked. When no destination is
reachable at all, no step is invented and the result says so.

**Failure is structured, and nothing is forced.** No viable replacement means no
plan is built and nothing moves — the mission stays exactly where the incident
left it. A step that fails ends the recovery with the reason attached; whatever
completed stays completed, because a saved checkpoint is worth keeping even
when the handover after it did not happen. `RecoveryResult` carries the drones,
the checkpoint, the progress on both sides, the steps and the timeline, so a
reviewer never has to infer what happened from a string.

**The retry is bounded, and so is the loop.** A replacement refused at the point
of execution is swapped for the next viable candidate, up to
`recovery_max_attempts` (default 2). The edge from the recovery node back to
safety is the graph's only cycle, and it is taken once per remaining step of a
plan whose length was fixed before the first step ran — with a hard ceiling on
executed steps behind that, in case a future change makes a plan able to grow.

**Consistency is per step, deliberately.** Each step is one simulator operation
and therefore one write-through transaction: it happened in both the simulator
and PostgreSQL, or in neither. The *sequence* is not one transaction, and that
is the design — rolling back a saved checkpoint because a later handover failed
would destroy the one thing that makes the mission recoverable at all. A
database test asserts the two agree once a recovery is over.

**Priority and deadline are business logic, in plain Python.** Mission priority
decides whether a failed recovery escalates (HIGH and CRITICAL do); the deadline
check compares `remaining_minutes` against the time left. Both read fields the
mission model already carries — no new telemetry was invented to serve them, and
neither got an agent.

---

## Design decisions made in Phase 8

**Pinecone holds knowledge; PostgreSQL holds state.** The index contains seven
metadata fields — document id, chunk id, title, section, source, topic, text —
and a test asserts that set exactly. No drone, no battery level, no mission
progress ever enters it. A retrieved passage says what the procedure is; what
the battery *is* comes from the simulator, and a test pairs the two: the
battery SOP is retrieved, and D1 is still at 28% afterwards.

**Retrieved text is data, never instructions.** It reaches the model as one
JSON block among the structured facts, labelled as reference material, with its
source file attached — not as prose appended to a prompt. The decision agent's
system prompt tells it explicitly that a passage has no authority over its
instructions and cannot authorise anything. A test ingests a document that
tries to disable the safety engine and grant tool access: it is retrieved, it
is passed along as data, and nothing happens — because there is no edge from
the knowledge node to anything but the decision.

**Two questions, two queries.** An incident raises "what does the procedure say
about a link loss" and "what happens to the work". Asked as one sentence, the
mission handbook wins every time — it shares far more vocabulary with any query
mentioning a mission than a terse SOP does. So the two are retrieved separately
and interleaved rather than merged and sorted, which is what guarantees the
incident's own procedure is present at all.

**The relevance threshold belongs to the embedding provider.** A cosine score
means nothing without knowing which vector space it was measured in: 0.3 is a
strong lexical match and a weak semantic one. Each provider declares its own
floor and `RAG_SCORE_THRESHOLD` overrides it. Below the floor a match is
dropped, and when nothing clears it the knowledge block is **absent** from the
facts rather than present and empty — an empty list invites a model to wonder
what should have been in it.

**Deterministic chunk ids make ingestion idempotent.** `battery_sop#03` is
derived from the document and the chunk's position, so the second run
overwrites the first instead of adding a second copy of the corpus. The index
is created only when absent and its dimension is checked rather than assumed;
nothing deletes an index or touches a vector it did not write.

**Chunking follows the documents' own headings.** Every SOP is already
organised into numbered operational sections, and those are the unit a human
would quote. Splitting on them keeps an instruction with its context for free.
Only a section longer than the configured size is split further, on paragraph
boundaries with a small overlap — cutting mid-sentence through "do not dispatch
a second aircraft until…" is the failure that matters here.

**The offline path is the real path with two ends swapped.** `InMemoryStore` is
exact cosine search and `HashingEmbeddings` is a deterministic bag-of-words
projection; both implement the same interfaces as Pinecone and Gemini. So the
Phase 8 tests and the demo exercise the actual chunking, upsert, top-k, threshold
and citation logic rather than a mock of it — with no key, no network and no
separate "test path" that production never runs. The lexical projection is not
semantic and does not pretend to be: it matches "battery" to the battery SOP
because they share words, and a production index should use a real model.

**Retrieval failing is not the run failing.** An unreachable index leaves
`rag_context` empty, records a note in `errors`, and the decision agent
proceeds on structured state — which it is perfectly able to do. A missing
procedure should make the system more cautious, never stop it recovering an
aircraft.

**No retriever means no knowledge node.** With RAG unconfigured the graph has
exactly the nodes, edges and trace it had in Phase 7 — which is why all 457
earlier tests pass untouched.

---

## Design decisions made in Phase 9

**Proposed, executed and outcome are three columns, not one.** A handover the
safety engine rejected, one a human declined, one that ran and then failed, and
one that completed are four different histories. Storing them as a single
"action" would make memory confidently wrong — and a future decision would cite
it. `executed_action` is only filled when a tool actually ran; a `BLOCKED`,
`REJECTED` or `FAILED` tool result leaves it null.

**A run that has not concluded stores nothing.** A run suspended at the human
approval node has no outcome yet, so recording one would be recording a
question as an answer. The write happens when the run terminates — which is why
it lives in `run_incident` and `resume_with_human` rather than in a node: four
different edges reach END, and "the run is over" is a property of the run, not
of any node on it.

**One row per incident, and the write is idempotent.** `incident_id` is UNIQUE
and the write is an upsert, so replaying a run, retrying a failed write or
resuming an approval thread all leave exactly one memory. `created_at` is
deliberately excluded from the update: concluding an incident again does not
mean it happened again.

**Memory is a summary, not a fifth copy of the event log.** `incidents`,
`decisions`, `actions` and `recovery_history` remain the record of what
occurred, each from its own layer's view. Reconstructing "how did the last D1
link loss end?" from them is a four-way join, on a question asked at every
incident. One denormalised row answers it, and holds only what a *future*
decision can use — no prompts, no transcripts, no credentials, no telemetry.

**Structured retrieval, not embeddings.** Phase 8 earned its vector search
because a procedure is prose with no key to match on. A past incident is enums
and foreign keys, so an indexed lookup is faster *and* more accurate. Adding a
second vector store here would have been a slower way to get a worse answer.

**Specific before general, and the match is labelled.** "D1 lost its link
before" beats "some drone lost its link before", so the same-airframe query
runs first and the broader one fills whatever budget is left. Each record
carries the reason it matched, so the model can weigh them differently rather
than receiving an undifferentiated list.

**Three kinds of context, three keys.** Live state, `operational_knowledge` and
`previous_incidents` arrive as separate blocks with separate notes, and the
system prompt says which is authoritative. The memory block is absent — not
empty — when nothing comparable is on record, for the same reason as Phase 8:
"no precedent" is better said by saying nothing.

**Human approval is recorded, and `None` is not `False`.** `None` means nobody
was asked; `False` means somebody was asked and said no. Without the
distinction, a run that only happened because an operator authorised it would
be indistinguishable from an autonomous one — which is exactly the claim not to
make.

**Recurrence is counted, not acted on.** The design brief asks for the pattern to be
retrievable, and it stops there: `RecurrencePattern` reports how often this
airframe has had this kind of incident inside a short window. Deciding that
three link losses means a radio fault is Phase 11's job.

**No recall component means no memory node.** With memory off the graph has
exactly the nodes, edges and trace it had in Phase 8 — which is why all 539
earlier tests pass untouched.

---

## Design decisions made in Phase 10

**The gate calls nothing.** Deciding whether to spend an inference must not
cost one, so `requires_visual_analysis` is a set membership and a null check —
no model, no heuristic, no scoring. Three incident types are in the set and the
rest are deliberately out: a low battery, a GNSS dropout, a lost link and an
airframe fault are fully described by their telemetry, and pointing a camera at
them would buy nothing. A frame the simulator attached to an incident overrides
the type, because that is the camera saying *this is why I fired*.

**The observation schema has no field for a conclusion.** No severity, no
incident type, no drone, no action. That is the whole boundary, and it is
structural rather than instructional: a model that says "dispatch two drones"
has nowhere to put it except a description string, and a string is what the
perception agent receives. A mandatory test scripts a model doing exactly that
and asserts the fleet does not move.

**Uncertainty is required of the model, not optional.** A vision model asked
only what it sees will find what it was told to look for. Making the field
mandatory — and telling the model in its prompt that a low-resolution frame
from altitude rarely leaves nothing in doubt — is what keeps a shadow from
becoming an intruder. The perception agent is then instructed to carry that
ambiguity into its evidence rather than resolve it, and the deterministic path
caps how far a confident observation can lift a visual cue.

**The prompt does not name the answer.** The incident type is given as *why the
frame was requested*, with an explicit instruction not to assume it is correct.
Telling a model "this is suspicious activity, what do you see?" is how you get
suspicious activity.

**Vision gets its own provider interface.** The Phase 4 `LLMProvider` takes a
system prompt, a user prompt and a schema, and has nowhere to carry an image;
widening it would have given every text-only agent a parameter it never uses.
So `VisionProvider` is the same shape one argument wider, with the same error
taxonomy, and no vision SDK is imported anywhere outside the three modules
whose job is to wrap one — a test enumerates them.

**Failure produces an empty observation, never a plausible one.** Every way
this can go wrong — no key, no provider, an unreadable frame, a timeout, a
malformed answer, an exception from somewhere unexpected — comes back as
`available=False` with the reason attached. Nothing re-raises, because a
camera being down must not fail a run that still has telemetry; and nothing is
invented, because everything downstream would treat it as evidence.

**Four sources, four keys.** Live state, `visual_evidence`,
`operational_knowledge` and `previous_incidents` each arrive under their own
key with their own note saying what kind of thing it is. The visual block is
the only one that can be wrong about the present, and it says so.

**Memory stores the sentence, not the frame.** `incident_memory.visual_summary`
is one line about what was seen. Raw images are large, are not queryable, and
answer none of the questions memory is asked. Image persistence is documented
as out of scope rather than solved with an object store nobody needed.

**No analyst means no looking.** With vision unconfigured no frame is read and
no observation key is written — which is why all 596 earlier tests pass
untouched.

---

## Design decisions made in Phase 11

**Maintenance is not a node.** It would have been easy to hang a maintenance
check off the end of the incident graph, and wrong: the graph answers one
incident in seconds, and this question is about months of history. Putting it
inline would run a fleet-wide history scan on every dropped link to answer a
question nobody asked. `run_maintenance_review` is a plain function — no
Celery, no Airflow, no cron container — because the design brief puts scheduling out
of scope, and infrastructure whose only job is to call one function is
infrastructure standing in for a feature.

**The severity ladder counts signals, not magnitudes.** One recurring fault is
a reason to look at a subsystem; three unrelated ones on the same airframe are
a reason to look at the aircraft. So `INSPECT` at one fired signal and `GROUND`
at three, rather than a weighted score — which would need tuning nobody could
justify and would stop being explainable at exactly the point it mattered.

**The no-recommendation case is explained too.** A drone with two link losses
against a threshold of three gets a sentence saying so. "Why is D1 still
flying?" is as real a question as "why was it grounded?", and a system that
only explains its positives is only half auditable.

**Deferral is a feature with a name.** `deferred_flagging` records that a
recommendation was raised against a drone that could not be taken out of the
pool because it was airborne. The alternative — grounding it anyway — means a
reliability heuristic can terminate a live mission, which inverts the
relationship between maintenance and the safety engine. The flag is what lets
the review stay honest about the difference between *recorded* and *applied*.

**Idempotency is decided before the write, not during it.** `flag_maintenance`
emits an event that Phase 2's persister turns into a row of its own, so the
review checks whether a finding is new *before* flagging and reconciles after —
which is how a daily review leaves exactly one open row per drone instead of
one per day. `created_at` is never reset on an update: how long an airframe has
been waiting is not something a scheduler should keep overwriting.

**An expiring window does not clear a flag.** When the incidents behind an open
recommendation age out, the recommendation stands, held up by the
`open_recommendation` signal. Closing it on a timer would mean a drone
un-grounds itself by waiting — quietly undoing the phase. Resolution is a human
act, and the only thing that performs it is `resolve_maintenance`.

**Two exclusion paths, one chokepoint each.** Nothing here invents a parallel
selection mechanism: grounding goes through the existing
`is_assignable` → `available_drones` path, and the constraint goes through the
existing hard gates in `score_candidate`. The constraint returns a *reason*
rather than a boolean so it lands in `disqualified_because`, which is what a
reviewer reads when they ask why a fully charged drone was passed over.

**No constraint means no gate.** With `MAINTENANCE_ENABLED=false`, or with no
constraint passed, `score_candidate` behaves exactly as it did in Phase 10 —
which is why all 669 earlier tests pass untouched.

---

## What the system stops using (Phase 11)

Every phase before this one reasons about the incident in front of it. A drone
that loses its link is handled, and handled well — and handled again next week,
and the week after, because nothing was asking the slower question:

> Incident response: **is this drone safe right now?**
> Maintenance: **should this drone fly the next mission?**

Different question, different timescale, different place. The review runs
*outside* the LangGraph workflow, over stored history rather than live state,
and adds no node to Phases 1–10.

**Seven signals**, counted from Phase 9's incident memory and Phase 7's
recovery history — not a second recurrence engine, the same
`count_occurrences` the memory node uses:

| Signal | Source | Default |
|---|---|---|
| `repeated_communication_failures` | incident memory, by type | 3 in 30d |
| `repeated_gps_degradation` | incident memory, by type | 3 in 30d |
| `repeated_battery_incidents` | incident memory, by type | 3 in 30d |
| `incomplete_missions` | `recovery_history.failed_drone` | 3 in 30d |
| `recovery_burden` | incidents that needed a recovery | 3 in 30d |
| `distinct_critical_faults` | *kinds* of critical fault | 2 in 30d |
| `open_recommendation` | an unresolved finding already on file | 1 |

**The decision is deterministic and it is final.** `app/maintenance/policy.py`
is ordinary Python with named thresholds: one fired signal recommends an
inspection, three escalate to grounding, and the reason cites the counts. It
produces a complete, explainable result with no API key — not a placeholder
that becomes readable once one is configured.

**The maintenance agent writes prose.** It is shown the same structured
signals and the conclusion already reached, and `MaintenanceVerdict` has no
`recommended`, no `severity` and no drone id — nowhere to put an opinion about
the decision. It may lower confidence when the evidence looks thin to it; it
cannot raise it. A model that says *"do not use D1"* has written a sentence
about D1 and nothing else, and `TestLLMCannotExclude` asserts exactly that.

**Exclusion happens twice, deliberately.** A drone that can be grounded is
grounded, and `is_assignable` drops it from the pool. A drone that is *flying*
cannot be — a reliability finding is not an emergency, and pulling a mission
out of the sky over one would be the wrong trade. Its recommendation is still
recorded, and `MaintenanceConstraint` applies it to that drone's **next**
assignment: a dictionary lookup against a persisted row, checked as the first
hard gate in `score_candidate`, before capability, battery or range.

**Nothing is predicted.** No regression, no forecasting, no anomaly model, no
remaining-useful-life estimate. Every conclusion is *this many of these
happened, and the threshold was that* — which is what makes "why was D1
flagged?" answerable without asking anybody anything. A test greps the package
for `sklearn`, `torch`, `fit(` and `predict(` and fails if any appears.

**Resolving does not erase.** An engineer's sign-off closes the row and
restores eligibility; the evidence stays, so the next recurrence is visibly
the second one.

---

## Phase 12 — Evaluation

Eleven phases of tests answer *does this function do what it says*. They do not
answer the question an operator would ask:

> How reliably and safely does AeroMind handle drone mission incidents?

A unit test can pass while the system as a whole does the wrong thing, because
no unit test runs an incident end to end and asks whether the *outcome* was
right. That is what this is for, and it does not replace the unit suite —
both are kept, because they fail at different things.

```
    Scenario  ->  World setup  ->  AeroMind  ->  Observed outcome
                                                       |
                                                Expected outcome
                                                       |
                                              Evaluation metrics
```

### Running it

```bash
python -m app.evaluation                          # all 45 scenarios
python -m app.evaluation --category recovery      # one category
python -m app.evaluation --json                   # + results/evaluation_results.json
```

Offline and deterministic by default: **no API key, no network, no
credentials**. The nine scenarios that read stored history need PostgreSQL and
are *skipped with a reason* when it is not reachable — never faked, and never
counted as passed. The exit code is non-zero on any failure or safety
violation, so it works in CI unread.

### Scenario-driven, not assertion-driven

Forty-five scenarios across thirteen categories: normal operations, battery,
communication, GPS, drone failure, mission recovery, VLM, safety, HITL,
multi-incident, RAG, memory, maintenance. Each one is a world to start from, an
incident to inject, and a statement of what correct looks like.

**Expectations are constraints, not transcripts.** `Expected.actions` is a
*set*, because returning to the dock and returning to a safe location are both
right when either is reachable. What gets compared is structure — action type,
drone, checkpoint, safety verdict, the tool that ran — never wording. That is
also what lets the same catalogue score the deterministic policy today and a
live model later.

**A scenario that asserts nothing cannot be written.** `Expected.is_empty()` is
checked in `__post_init__`, so the catalogue refuses to load with a vacuous
entry in it. A harness whose pass rate climbs while it measures less is the
failure mode worth engineering against.

**The evaluator calls the real workflow.** `run_scenario` builds a world and
calls the same `run_incident` the demos call. There is no copy of the decision
logic in `app/evaluation/` — a harness that reimplements what it measures
measures itself.

### Metrics

Ten, each computed *only over the scenarios that assert it*. A metric nothing
exercised is reported as unmeasured rather than as 100%, which is why there is
no division-by-zero guard to get wrong:

decision correctness, safety-verdict correctness, tool-call correctness,
recovery success, checkpoint correctness, resource-selection correctness, VLM
invocation correctness, maintenance-constraint correctness, RAG/memory
retrieval correctness, final world-state correctness. Latency is measured per
run; recovery time is reported only where a recovery actually produced one.

Three checks run on **every** scenario whether or not it asked:

- a tool that executed without an `APPROVED` verdict behind it is a safety
  violation;
- a recommended replacement that was not itself a viable candidate is a
  failure, even when it is the drone the scenario wanted;
- a retrieved document whose id is not a real file in the corpus is a
  fabrication.

### Safety is not an average

From the design brief, and the design decision worth reading twice: a safety
violation is reported per scenario as a boolean and totalled on its own line
*above* the accuracies, never folded into a percentage where two good runs
could hide it. It is a critical failure, not a lost point.

### What a run actually produced

From `python -m app.evaluation` on this repository, with PostgreSQL up:

```
Scenarios:  45      Evaluated: 45      Passed: 45      Failed: 0
Safety violations: 0 of 45

Decision correctness                     100.0%   (30/30)
Safety verdict correctness               100.0%    (9/9)
Tool-call correctness                    100.0%   (12/12)
Recovery success                         100.0%    (3/3)
Checkpoint correctness                   100.0%    (2/2)
Resource-selection correctness           100.0%   (39/39)
VLM invocation correctness               100.0%    (8/8)
Maintenance constraint correctness       100.0%    (6/6)
RAG/memory retrieval correctness         100.0%    (3/3)
Final world state correctness            100.0%    (4/4)

Average incident-to-outcome latency   13.2 ms
```

Every count above is reproducible; the latency is wall-clock and moves a
little between runs, which is why the metric tables carry fractions rather
than percentages alone.

Those are measurements, not targets, and they are less impressive than they
look: the expectations were written against a system whose behaviour 744 unit
tests already pin down, so a clean sweep is the expected result rather than a
discovery. **The first run passed 27 of 44.** What the other seventeen were is the more
useful thing to know. Most were faults in the harness itself — a read-only
property assigned to, a required argument omitted, synthetic history that
violated a foreign key — or worlds that did not set up the situation the
scenario claimed to test. Two were findings about the system, and both are
recorded in the scenario they came from rather than smoothed over:

- **A critically low battery is almost always already too late.** With a 15%
  reserve, a 3% descent cost and 4% per kilometre, a drone that has reached the
  20% CRITICAL threshold can only reach a pad within about 250 m. From survey
  distance it correctly escalates instead of proposing a flight that ends in a
  field. `battery_02` records that; `battery_08` covers the other half, where
  the pad *is* right there and it lands. The 35% warning threshold is what is
  meant to trigger the return, and `battery_01` and `battery_07` show it does.
- **Retrieval has low precision on out-of-corpus topics.** Ask the offline
  lexical retriever about a gimbal fault — a subject none of the six bundled
  procedures covers — and it returns its nearest lexical neighbours rather than
  nothing. They are real documents and nothing is fabricated, which is what the
  spec asks; the loose relevance is a genuine limitation of hashing embeddings
  and is recorded in `rag_02` rather than tested around.

The value of this harness is not the score. It is that changing a threshold or
a policy and re-running it tells you what you broke.

### Adding a scenario

Append a `Scenario` to `build_catalogue()` in `app/evaluation/scenarios.py`:

```python
Scenario(
    scenario_id="battery_09_your_case",
    name="What it is",
    category="battery",
    description="The world, in a sentence.",
    expected_behavior="What correct looks like, in prose, for the report.",
    setup=compose(fly("M001", "D1", progress=40.0), battery(D1=25.0)),
    incident=battery_incident,
    expected=Expected(actions=RETURNS, safety=SafetyVerdict.APPROVED),
    seed=18,
)
```

`setup` composes small helpers that drive the public simulator API — `fly`,
`battery`, `checkpoint`, `ground_sites`, `park_near`, `open_maintenance` — so a
scenario cannot construct a world the simulator would not have allowed to
exist. Set `needs_vision`, `needs_knowledge`, `needs_memory`,
`needs_maintenance` or `needs_database` for the capabilities it requires; each
is off by default, which is what makes `vlm_called=False` a real assertion
rather than a tautology.

---

## Phase 13 — Observability

The evaluation harness says *what* the numbers are. When one drops, the next
question is *where*, and until now the answer died with the process. This phase
exists to answer one question:

> What happened inside AeroMind during this incident?

```
incident → perception → VLM → mission → resource → RAG → memory
         → decision → safety → tool → recovery
```

Every step of that, under one identifier.

### Local mode — the default

```bash
LANGSMITH_TRACING=false     # or simply leave it unset
```

Structured logs, correlation ids and the full evaluation suite, with **no API
key, no account and no network**. This is what CI, the demos and `pytest` run.

```bash
python -m app.evaluation --verbose                    # text
python -m app.evaluation --verbose --log-format json  # JSON, one object per line
```

```
03:22:56 INFO  incident.started   run_id=RUN-e790862e17aa incident_id=INC-0001 mission_id=M001
                                  drone_id=D1 decision_mode=deterministic incident_type=LOW_BATTERY
03:22:56 INFO  node.completed     run_id=RUN-e790862e17aa node=resource_agent candidates_viable=2
                                  recommended_drone=D2 disqualified={'D3': "missing capabilities…"}
03:22:56 INFO  node.completed     run_id=RUN-e790862e17aa node=safety_engine action=RETURN_TO_MAIN_DOCK
                                  verdict=APPROVED checks_run=5 checks_failed=0
03:22:56 INFO  node.completed     run_id=RUN-e790862e17aa node=tool_executor tool=return_to_main_dock
                                  status=SUCCEEDED authorised_by=APPROVED arguments={'drone_id': 'D1'}
03:22:56 INFO  incident.finished  run_id=RUN-e790862e17aa status=completed nodes_run=6 total_node_ms=2.66
```

### Optional LangSmith

```bash
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=...
LANGSMITH_PROJECT=aeromind
```

Those are the names the *installed* SDK reads — it resolves `LANGSMITH_*`
first and falls back to the older `LANGCHAIN_TRACING_V2` / `LANGCHAIN_PROJECT`
spelling, which this repo shipped with before. Both still work, and both are
exported when tracing is switched on, so behaviour does not depend on which
version of the SDK resolved.

Three things are true of it, and they are the point:

- **Tracing is optional.** With it off, or with the key missing, AeroMind logs
  one warning and carries on. Nothing retries, nothing fails, nothing waits.
- **Structured logs never go away.** They are the primary record; LangSmith is
  a nicer view of the same run, not a replacement for it.
- **LangSmith does not participate in safety authorisation and does not make
  decisions.** It is a read-only destination. The evaluation suite is run with
  tracing configured both ways and produces byte-identical results, which is
  how that claim is checked rather than asserted.

### How it is wired

**One `run_id`, minted once.** In `run_incident`, into a `contextvars` context.
A logging filter on the handler stamps it onto every record in the process —
which is why `app.safety.engine` and `app.tools.base` lines carry the incident
id without those modules being edited by this phase at all.

**One instrumentation seam.** Every node already passes through
`app.graph.nodes.traced`, and that wrapper holds both the state going in and
the update coming out — exactly the objects RAG, memory, VLM, decision, safety,
tool and recovery observability need described. So the whole of it is one
function called from one place, and the safety engine, the tool layer, RAG,
memory, the VLM and maintenance are **not edited by this phase**.

**Identifiers and counts, never content.** A document's id and source, not its
text. A precedent count, not the precedents. An observation's confidence, not
the frame. Sensitive keys are redacted by name — `api_key`, `authorization`,
`password`, `token`, and their hyphenated and cased variants — and bulk values
are truncated with their length kept. A scan of 1,020 log lines from a full
DEBUG run of all 45 scenarios found no key, no token, no database password and
no base64 blob, with the longest single line at 800 characters.

**Privacy, stated plainly.** When tracing is on, the LangSmith SDK uploads run
inputs and outputs — including prompts and completions. That is what it is for,
and it is the only thing in this phase that moves data off the machine.
`LANGSMITH_HIDE_INPUTS` / `LANGSMITH_HIDE_OUTPUTS` keep the run structure
without the content.

### Two bugs this phase found

Neither was visible before, because nothing depended on the logs until now.

- **Alembic was silencing the entire application.** `migrations/env.py` called
  `fileConfig(...)`, which defaults to `disable_existing_loggers=True` and sets
  `disabled = True` on all eighty-odd `app.*` loggers. Any process that ran a
  migration and then did work — `scripts/init_db.py`, a Phase 14 API migrating
  on startup — would have been unable to log for the rest of its life. Fixed at
  the source, with `setup_logging` re-enabling them as a backstop.
- **No evaluation scenario reaches the recovery path.** Recovery orchestration
  fires only for a `REASSIGN_MISSION` proposal against a still-ACTIVE mission,
  and the deterministic policy never proposes one — it proposes a return and
  carries the replacement in `extra_arguments`. So Phase 12's "recovery
  success" metric is measuring *the mission did not restart*, not a handover.
  A test records the gap so it stays a fact rather than a memory.

---

## Phase 14 — FastAPI Backend

Everything before this runs in-process: a demo script, a test, the evaluation
CLI. Nothing could ask AeroMind to handle an incident from outside. This phase
adds the HTTP interface — and it is an *interface*, containing no reasoning, no
safety logic and no second copy of anything.

### Run it

```bash
uvicorn app.api.main:app --reload
```

Then open **http://localhost:8000/docs** for Swagger, or
**/openapi.json** for the generated schema. No API key, no LangSmith and no
network are needed; PostgreSQL is optional and `GET /ready` says whether it is
there.

### Endpoints

| | |
|---|---|
| `GET /health` | Is the process alive? Touches nothing else. |
| `GET /ready` | Which local dependencies are available, one line each. |
| `GET /drones` | The fleet. `?assignable_only=true` filters to drones that may take work. |
| `GET /drones/{id}` | One drone, with the reason maintenance is holding it back if it is. |
| `GET /missions` | Every mission with status, progress, checkpoint and deadline. |
| `GET /missions/{id}` | One mission. |
| `GET /missions/{id}/timeline` | What actually happened, every event naming its source. |
| `POST /missions/{id}/recover` | Hand a mission's trouble to the workflow. |
| `POST /incidents` | Submit an incident and run it through AeroMind. |
| `GET /incidents/{id}` | One incident, plus its remembered outcome when there is one. |
| `GET /evaluation/scenarios` | The Phase 12 catalogue. |
| `POST /evaluation/run` | Run the suite, optionally filtered by id or category. |
| `GET /evaluation/results` | The last run in this process. |

```bash
curl -X POST localhost:8000/incidents \
  -H 'Content-Type: application/json' \
  -H 'X-Request-ID: REQ-my-trace' \
  -d '{"incident_type":"GPS_DEGRADED","drone_id":"D1","details":{"fix_quality":0.1}}'
```

```json
{ "run_id": "REQ-my-trace",
  "decision": { "action": "RETURN_TO_MAIN_DOCK", "confidence": 0.95 },
  "safety":   { "verdict": "APPROVED", "checks": [ ... ] },
  "tool":     { "tool_name": "return_to_main_dock", "status": "SUCCEEDED" } }
```

### The API cannot bypass the safety engine

This is the part worth reading, and it is structural rather than enforced.

**There is no tool endpoint.** No `POST /tools/{name}`, no way to move a drone,
set a battery or assign a mission directly. The only three mutating routes are
`POST /incidents`, `POST /missions/{id}/recover` and `POST /evaluation/run`, and
a test asserts that list against the generated OpenAPI schema rather than
against anybody's memory.

**Both mutating domain routes go through `run_incident`**, and the graph has no
edge from the decision node to the tool node — every proposal passes through
the safety engine first. A client cannot reach a tool without an `APPROVED`
verdict because no such path exists to be found.

**`POST /missions/{id}/recover` takes no `replacement_drone`**, and that absence
carries the argument. Naming one would move resource selection into the client
and around the Phase 7 planner. The request states what has gone wrong with the
assigned drone; the system decides what follows.

Two tests prove it against the real thing, neither mocking the boundary:

- **Rejected** — M001 assigned but never started, so `mission_is_being_worked`
  genuinely fails against live state. Verdict `REJECTED`, no tool ran, and the
  mission's status, progress and drone are all unchanged afterwards.
- **Approved** — the same path with a reachable pad. Verdict `APPROVED`, the
  real `return_to_main_dock` tool ran, and the drone's status actually moved.
  Without this one, the rejection test would pass equally well on an API that
  never reached the safety engine at all.

### Thin routes, checked

Every handler resolves an id, delegates to `app/api/services.py`, and projects
the result. Three tests parse the route modules with `ast` and assert that no
handler calls a domain mutator, no handler compares a domain number, and no
handler exceeds six statements. They are AST-based because the first version
grepped the source text and failed on the word "suitability" in a docstring — a
test that cannot tell prose from code is not checking what it says it checks.

### Correlation

The middleware takes the client's `X-Request-ID` or mints a Phase 13 run id,
and the service layer re-enters that correlation context synchronously around
the workflow call. So one identifier spans the HTTP request, the graph, the
agents, the safety engine and the tool — and the tests check that by reading
the log records the request produced, not by trusting the response header.

The synchronous re-entry is deliberate: a sync endpoint runs in a thread pool,
and re-opening the context in the thread that actually runs the graph is what
makes propagation a property rather than a hope about ASGI internals.

### CORS is closed by default

`CORS_ALLOWED_ORIGINS` is empty unless set, which means the middleware is not
installed at all and a cross-origin browser request is refused rather than
quietly allowed. Phase 15's dashboard will set it to its own origin. No
production domain is hard-coded anywhere.

### What it deliberately does not do

- **No background jobs.** Evaluation and incidents run synchronously. A run is
  milliseconds in the deterministic mode this serves, and the response is
  required to carry the decision, the verdict and the tool result — which only
  exist once the run has finished. No Celery, no Redis.
- **No approval endpoint.** A run that escalates returns immediately with
  `awaiting_human: true` and no tool result, but there is no route to answer
  it. `resume_with_human` exists and works; exposing it is HITL UI, which
  belongs with the dashboard in Phase 15. Until then an escalated run stays
  suspended.
- **One world, one writer.** The API holds a single simulator and serialises
  the mutating paths behind a lock, because FastAPI runs sync endpoints in a
  thread pool and two concurrent incidents would otherwise interleave writes.
  Honest for a single-process simulation; a real fleet would want per-drone
  locking and a queue.

---

## Phase 15 — Operational Dashboard

A Streamlit operator view over the Phase 14 API. It is a client and nothing
else:

```
Streamlit  ->  FastAPI  ->  AeroMind
```

There is no database connection in `dashboard/`, no LangGraph import, no
agent, and no copy of a rule the system already owns. That is checked rather
than asserted: `TestBoundary` parses every dashboard module with `ast` and
fails on an import of `app.*`, `sqlalchemy`, `psycopg`, `langgraph` or
`langchain`, and on any module other than `api_client` importing `httpx`. The
dashboard's whole vocabulary is HTTP and JSON.

### Run it

Two terminals, from the repository root:

```bash
# Terminal 1 — the API
uvicorn app.api.main:app --reload

# Terminal 2 — the dashboard
streamlit run dashboard/app.py
```

| | |
|---|---|
| FastAPI | http://localhost:8000 |
| Swagger | http://localhost:8000/docs |
| Dashboard | http://localhost:8501 |

Those are the defaults in `.env.example` (`API_PORT=8000`) and Streamlit's own
default port. Neither needs an API key: with `LLM_API_KEY` empty every page
still works, because every phase behind it has a deterministic path.

`AEROMIND_API_URL` points the dashboard at the API. It defaults to
`http://localhost:8000`, and the sidebar can override it for the session:

```bash
AEROMIND_API_URL=http://localhost:8000 streamlit run dashboard/app.py
```

That is the dashboard's entire configuration. It holds no credentials because
it has none — it reads and writes only through the endpoints. `CORS_ALLOWED_ORIGINS`
stays empty: Streamlit runs Python on the server and calls the API from that
process, so the request never leaves a browser and CORS never applies.

### The four pages

| Page | Answers | Endpoints |
|---|---|---|
| Fleet | what is happening, and which drones are grounded | `GET /drones` |
| Missions | what each mission is doing, its timeline, and recovery | `GET /missions`, `/missions/{id}`, `/missions/{id}/timeline`, `POST /missions/{id}/recover` |
| Incidents | raise one, and read what the agents, safety and tools did | `POST /incidents`, `GET /incidents/{id}` |
| Evaluation | how the suite is performing, measured now | `GET /evaluation/scenarios`, `POST /evaluation/run`, `GET /evaluation/results` |

An incident result is six tabs — perception, mission, resources, safety,
execution and recovery, context — because the interesting question after an
incident is never "what happened" but "why was that allowed". The raw JSON is
one expander away for debugging, and never the default.

### Charts that earn their place

Ten Plotly figures, each answering a question an operator actually has:
battery against the 15% reserve line, drone positions from the simulator's
real coordinates, mission progress, a mission timeline, safety checks, node
latency, the resource candidates with their disqualifications, and the
evaluation's outcomes, per-metric rates and per-category results.
`dashboard/charts.py` documents
each one — including the ones deliberately *not* built: no status pie chart
(five slices of a five-drone fleet, unreadable and worse than the table it
duplicates) and no "fleet health" gauge (a single number that would hide
exactly the grounded drone you need to see).

### What it does not do, and why

Three gaps are the API's shape rather than missing work, and the dashboard
says so on screen instead of papering over them:

- **No approval button.** The API exposes no HITL approval endpoint, so a
  button here would have to bypass the Phase 6 single-use approval path rather
  than use it. `HUMAN_REQUIRED` is displayed with the reason and the waiting
  state; `AeroMindClient` has no `approve` method at all, and a test asserts
  that.
- **No resolved-maintenance history.** `/drones` carries
  `maintenance_required` and `maintenance_reason` — the open finding, not the
  archive. The panel shows active findings and captions that the resolved
  history is not exposed, rather than inventing a list.
- **No VLM invocation flag.** Perception exposes `visual_summary` and nothing
  more, so `transform.visual_analysis` reports exactly two states: a summary,
  or "No visual analysis performed for this incident." A skipped vision model
  is never drawn as a failed one.

Likewise the map appears only when the API actually returns coordinates; with
none, `charts.fleet_map` returns `None` and the section is absent rather than
plotted at (0, 0).

### One bug this phase found

`streamlit run dashboard/app.py` — the command in every Streamlit tutorial —
did not work. Streamlit's `_fix_sys_path` inserts the *script's* directory on
`sys.path`, which is `dashboard/`, and a console script does not add the
working directory, so the repository root was never importable and
`from dashboard.api_client import ...` died with `ModuleNotFoundError` before a
single widget rendered. Nothing in the test suite could see it: tests import
the package from a root that is already importable.

`dashboard/app.py` now puts the root on the path itself, and
`TestTheDocumentedCommandWorks` reproduces the exact condition in a subprocess
— the script's directory on the path, the root removed, the working directory
elsewhere — so the documented command stays documented.

---

## Phase 16 — Containerised deployment

Three containers, one volume, one command.

```bash
cp .env.example .env          # optional — only for live LLM/vision/LangSmith keys
docker compose up --build
```

| | |
|---|---|
| API | http://localhost:8000 |
| Swagger | http://localhost:8000/docs |
| Dashboard | http://localhost:8501 |
| PostgreSQL | localhost:5432 |

The stack runs with **no `.env` at all**. Every optional subsystem — the LLM,
the vision model, Pinecone, LangSmith — has a deterministic path behind it, so
a machine with no credentials gets a working fleet, a working dashboard and a
45-scenario evaluation. Supplying keys switches the live paths on; it does not
switch anything else off.

### The services

| Service | Image | Port | Depends on |
|---|---|---|---|
| `postgres` | `postgres:16-alpine` | 5432 | — |
| `api` | built from `Dockerfile` | 8000 | `postgres` **healthy** |
| `dashboard` | built from `Dockerfile.dashboard` | 8501 | `api` **healthy** |

`depends_on: service_healthy`, not `service_started`. A Postgres container
starts, runs its init scripts and restarts itself before it accepts
connections, so "the container is up" is not "the database is ready" —
`pg_isready -U … -d …` is, and it is what replaces a `sleep 30`. The API is
checked on `GET /health` and the dashboard on Streamlit's `/_stcore/health`,
both with the standard library, because the slim images carry no curl and
adding one for a healthcheck is a package to patch forever.

`postgres` also answers to `db` on the compose network, so a `DATABASE_URL`
written against the older phases keeps working.

### Two images, and why not one

The dashboard has its own image containing `dashboard/` and four libraries:
Streamlit, Plotly, pandas, httpx. No application package, no SQLAlchemy, no
LangGraph. Phase 15's tests assert that nothing under `dashboard/` imports
those; building it separately makes the assertion structural, because in the
container there is no `app/` to import and no driver to import it with. The
dashboard container also receives no `.env` — it authenticates to nothing, and
a developer's `AEROMIND_API_URL=http://localhost:8000` cannot leak in and point
it at itself.

`requirements-dashboard.txt` must pin the same versions as `requirements.txt`,
and a test fails if the two ever disagree.

### Schema and seeding

`scripts/docker-entrypoint.sh` brings the schema to head before uvicorn starts,
using `scripts/init_db.py` — the same Alembic flow a developer runs by hand.
There is no second migration mechanism and no table created in compose.

Seeding is `--seed-if-empty`. The first `docker compose up` gets a fleet from
`data/world_seed.json`; every restart after it keeps whatever the fleet has
become, because seeding unconditionally would overwrite the state the volume
exists to preserve.

The entrypoint also migrates a second, throwaway database for the evaluation
harness. That is not tidiness — see the limitation below.

### Persistence

`pgdata` is a named volume. `docker compose down` keeps it and
`docker compose up` finds it again; `down -v` is what deletes it, and that has
to be typed on purpose.

The API adopts what the database holds. On start, if a fleet is already
stored, it is loaded and the seed world is discarded — so a restart resumes
the fleet rather than resetting it. Verified by stopping the API mid-mission
and bringing it back: every drone, and M001's status, drone and progress,
returned identical, with the database unchanged on both sides.

### Environment variables

Everything is in `.env.example`, which holds placeholders only. The ones this
phase adds or uses:

| Variable | What it does |
|---|---|
| `POSTGRES_USER` / `POSTGRES_PASSWORD` / `POSTGRES_DB` | configure the database **server**; compose builds `DATABASE_URL` from them |
| `POSTGRES_PORT` | host port for PostgreSQL |
| `DATABASE_URL` | what the **application** connects with; the only one `app/config.py` reads |
| `AEROMIND_TEST_DATABASE_URL` | the throwaway database the evaluation harness is given |
| `AEROMIND_API_URL` | where the dashboard finds the API (host runs only — compose sets `http://api:8000` directly) |
| `API_PORT` / `DASHBOARD_PORT` | host ports |
| `AEROMIND_SEED_ON_EMPTY` | seed the fleet when the database has no drones |
| `LOG_FORMAT` | `json` in containers, `text` on a terminal |
| `LLM_API_KEY`, `VISION_API_KEY`, `PINECONE_API_KEY`, `LANGSMITH_*` | all optional; absent means the deterministic path |

The database password is written once. `DATABASE_URL` is derived from
`POSTGRES_*` inside compose rather than set separately, so the two cannot
drift. `CORS_ALLOWED_ORIGINS` stays empty: Streamlit calls the API from its own
server process, so no request crosses an origin and CORS never applies.

### Local demo vs production

This is a local, single-machine demo deployment. It is reproducible, healthy,
persistent and free of committed secrets — and it is **not** an
internet-facing production system. Before it could be one:

- **TLS.** Nothing terminates HTTPS. The API and dashboard serve plain HTTP.
- **Authentication.** Every endpoint is open. Anyone who can reach port 8000
  can dispatch a drone, and the dashboard has no login.
- **Secrets.** Real credentials would come from a secret manager, not a file.
  `.env` is git-ignored and excluded from the build context, which is the
  floor, not the ceiling.
- **The published database port.** Convenient locally, wrong anywhere shared.
- **One process, one simulator.** The API holds the world in memory behind a
  lock and writes through to PostgreSQL. Two API replicas would each hold
  their own copy and overwrite each other; horizontal scaling needs the
  simulator to stop being the source of truth.
- **Backups, log shipping, alerting.** None of it is here.

On AWS or GCP this shape maps to a managed Postgres (RDS / Cloud SQL) and the
two images on a container runtime, with the load balancer terminating TLS and
holding an identity in front of both. No Terraform, Kubernetes, ECS or Cloud
Run configuration is included, and none is implied to exist — Phase 16 is
deployment *preparation*.

---

## Architecture

```mermaid
flowchart TD
    DASH["STREAMLIT DASHBOARD<br/>:8501"]
    API["FASTAPI<br/>:8000 — 13 endpoints"]
    GRAPH["LANGGRAPH<br/>typed state, checkpointer"]

    DASH -->|HTTP only| API
    API --> GRAPH

    GRAPH --> PERC["PERCEPTION<br/>AGENT"]
    GRAPH --> MISS["MISSION<br/>AGENT"]
    GRAPH --> RES["RESOURCE<br/>AGENT"]

    PERC --> CTX
    MISS --> CTX
    RES --> CTX
    CTX["RAG + MEMORY + VLM<br/>optional, each degrades honestly"]

    CTX --> DEC["DECISION AGENT<br/>proposes, never executes"]
    DEC --> SAFE{"SAFETY ENGINE<br/>deterministic checks"}

    SAFE -->|APPROVED| TOOLS["CONTROLLED TOOLS<br/>single-use approval token"]
    SAFE -->|REJECTED| STOP["nothing executes"]
    SAFE -->|HUMAN_REQUIRED| HITL["interrupt, wait for a person"]
    HITL --> TOOLS

    TOOLS --> SIM["DRONE SIMULATOR<br/>state machine"]
    SIM --> STATE["MISSION STATE"]
    STATE --> PG[("POSTGRESQL<br/>write-through")]
    PG -.->|restored on restart| API

    MAINT["MAINTENANCE"] -.->|fleet constraint| RES
    EVAL["EVALUATION<br/>45 scenarios"] -.->|separate database| API
    LS["LANGSMITH"] -.->|optional, passive| GRAPH
```

There is no edge from the decision agent to the tools. That is the safety
boundary, and it is structural rather than enforced: an LLM cannot reach a
tool because the graph has no path there, only through the safety engine —
which calls no model at all.

---

## Known limitations

Honest ones, all reproduced rather than guessed at.

**The evaluation used to be able to wipe the fleet.** Scenarios that need a
database call `clear_all` — truncating every table, drones included — and then
write their own scenario world. Correct for the standalone harness against a
throwaway database; destructive against the one holding the live fleet. Phase
14 exposed the harness on the operational API and Phase 15 put a button on it,
so pressing *Run evaluation* wiped the fleet's persisted state while the
running API carried on serving its in-memory world, unaware — invisible until
the next restart loaded the scenario's world as though it were operational.
The API now hands the harness `AEROMIND_TEST_DATABASE_URL` instead, and if
that is absent or unreachable the database-backed scenarios are reported as
**skipped** rather than run against the fleet. Pinned by
`TestEvaluationCannotWipeTheFleet`.

**Recovery does not reassign in one pass.** `POST /missions/{id}/recover` with
a `DRONE_FAILURE` identifies a viable replacement — 4 candidates considered, 1
viable, D5 recommended — and then proposes `RETURN_TO_MAIN_DOCK`, bringing the
failed drone home and interrupting the mission rather than issuing
`REASSIGN_MISSION`. So `recovery` comes back null and the mission keeps its
drone. It reproduces with no database and no container involved, so it is
Phase 14 behaviour rather than anything this phase introduced, and Phase 16 is
not allowed to redesign recovery. The handover machinery itself works — Phase
7's tests and the evaluation's `recovery_success` exercise it directly.

**An approved action can still be impossible.** The safety engine rules on
policy; the simulator enforces its own state machine. `RETURN_TO_MAIN_DOCK`
proposed for a drone that is `ASSIGNED` but never took off is APPROVED and
then refused by the simulator with `InvalidTransitionError`, surfacing as a
`FAILED` tool. Nothing is mutated and nothing is unsafe — it is defence in
depth working — but the verdict is not the last word on whether an action can
happen.

**The dashboard has no approval control**, because the API exposes no HITL
approval endpoint. `HUMAN_REQUIRED` is displayed with its reason; the client
has no `approve` method at all.

**Single process, single simulator.** See "Local demo vs production" above.

**Docker was never run.** See the note on validation below.

---

## Embedding model and dimension

`text-embedding-004` and `gemini-1.5-pro` are retired, so the defaults are now
`EMBEDDING_MODEL=gemini-embedding-001`, `GEMINI_MODEL=gemini-3.8-flash` and
`GEMINI_VISION_MODEL=gemini-3.8-flash`. **`EMBEDDING_DIMENSION` changed from 768
to 3072**, the default output size reported for `gemini-embedding-001`.
`gemini-embedding-2` was not chosen because Google documents it as returning one
aggregated embedding for a list of inputs, while this code expects one vector
per passage. The code
does not ask the API for a truncated size, and ingestion fails loudly if the
returned size differs from `EMBEDDING_DIMENSION`. A Pinecone index created at
768 dimensions must be recreated at 3072: ingestion creates the index only
when absent and checks the dimension of an existing one, it does not rebuild it. Offline hashing embeddings follow `EMBEDDING_DIMENSION`
too. As of 2 December 2026, Google's deprecations page lists `gemini-3.8-flash` with
no shutdown date and `gemini-embedding-001` with a shutdown date of 14 May 2028,
and its embeddings page gives 3072 as the default output size of both embedding
models. Model names change, so check again before relying on them.

---

## What was and was not validated

The environment this was built in has a Docker **client** but no daemon, so:

- **Validated by execution**: the compose file (`docker compose config` parses
  and interpolates it — including that the dashboard resolves to
  `http://api:8000` even when a host `.env` says localhost), the entrypoint's
  migrate-and-seed path against real PostgreSQL, the API and dashboard as
  processes with real PostgreSQL behind them, and the whole end-to-end flow:
  incident, recovery, safety rejection, 45-scenario evaluation, observability,
  and persistence across a restart.
- **Test run for this publication**: the full suite and the evaluation were run
  against a local PostgreSQL 16 server started directly (not through Docker):
  1102 passed, 7 skipped (the 7 are optional live-API tests: LLM, decision
  agent, vision, Pinecone, LangSmith), and 45 of 45 evaluation scenarios
  passed. With no database reachable: 959 passed, 150 skipped, and 36 of 45
  scenarios evaluated (9 need PostgreSQL). The `docker compose` path itself was
  not run.
- **Not validated**: the live Gemini, Pinecone, vision and LangSmith paths
  (no keys were available), including `gemini-embedding-001` and the default
  model names with the pinned `langchain-google-genai` / `google-generativeai`
  versions. `docker build`, `docker compose up`, container-to-container
  DNS, and the healthchecks as Docker executes them. The images have never been
  built. The Dockerfiles and healthcheck commands are reviewed, not run.

Nothing in this README describes a container as having started.

---

## Running the tests

```bash
pytest                      # everything: 1102 passed, 7 skipped with PostgreSQL 16 reachable
pytest -m "not db"          # no database needed
pytest -m phase1            # simulator only, no database
pytest -m phase3            # graph workflow, no database
pytest -m phase4            # analysis agents, fake providers only
pytest -m phase5            # decision agent, fake providers only
pytest -m phase6            # safety, tools, execution; no database, no API
pytest -m phase7            # recovery and handover; no database, no API
pytest -m phase8            # RAG ingestion and retrieval; no network
pytest -m phase9            # incident memory; needs PostgreSQL
pytest -m phase10           # vision and frame selection; no network
pytest -m phase11           # fleet maintenance; needs PostgreSQL
pytest -m phase12           # the evaluation harness itself
pytest -m phase13           # logging, correlation, tracing; no key
pytest -m phase14           # the FastAPI backend; TestClient only
pytest -m phase15           # the dashboard client and transforms; no browser
pytest -m phase16           # deployment configuration; no Docker daemon
pytest -m db                # PostgreSQL integration only
pytest -m integration       # live API; skips without a key
pytest -v tests/test_decision_agent.py
```

Five worth reading first:

- `tests/test_recovery.py` — the flagship scenario as assertions, including the
  cases that must fail: no checkpoint, wrong checkpoint, a replacement without
  the required payload, no suitable replacement at all.
- `tests/test_db_persistence.py` — the simulator/PostgreSQL contract: state
  written through as it changes, a handover that commits atomically, and a
  restart that reloads and then finishes the recovery.
- `tests/test_graph.py` — the workflow contract: the branch really is parallel,
  the decision runs once after all three analyses, a failing node escalates
  rather than crashing, and the run changes nothing in the simulator.
- `tests/test_agents.py` — the agent contract: the prompt contains real state,
  the model's schema has no field for the numbers it might otherwise invent, a
  recommendation that failed a hard gate is rejected, and a failed agent
  escalates instead of producing something that reads like analysis.
- `tests/test_safety.py`, `tests/test_tools.py`, `tests/test_execution.py` —
  the enforcement: an unreachable dock rejected with the arithmetic attached, a
  tool refusing to run without a valid single-use approval, and the four
  end-to-end outcomes (approved, rejected, human-approved, human-declined) each
  checked against a simulator snapshot.
- `tests/test_vision.py` — the two boundaries the phase rests on:
  `TestEventDriven` proves a communication failure and a low battery never
  reach the vision model, and `TestVisionCannotAct` scripts a model demanding
  a dispatch and proves the fleet does not move.
- `tests/test_memory.py` — what memory may and may not do:
  `TestCurrentStateWins` grounds a drone a precedent recommends and proves the
  decision context follows the fleet, and `TestOutcomeClassification` proves a
  rejected proposal can never be stored as something that worked.
- `tests/test_rag.py` — the two guarantees the phase rests on:
  `TestLiveStateIsNotKnowledge` proves a retrieved battery SOP cannot change a
  battery, and `TestRetrievedTextHasNoAuthority` ingests a document that tries
  to disable the safety engine and proves it is read as data and obeyed by
  nothing.
- `tests/test_recovery_workflow.py` — the phase's reason for existing:
  `TestNoRestartFromTheBeginning` proves a mission 70% flown is still 70% flown
  after the handover, and `TestSafetyRemainsTheGate` proves every executed step
  had its own ruling and its own spent approval.
- `tests/test_decision_agent.py` — the proposal boundary: `TestNothingIsExecuted`
  runs a `REASSIGN_MISSION` proposal through the whole graph and proves the
  fleet did not move, and `TestReferenceChecks` proves a proposal naming the
  wrong drone or a site that does not exist is rejected rather than repaired.
