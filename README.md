# Prior Authorization Drafting Agent

**A production-shaped AI agent that reads a payer's medical policy, maps each coverage criterion to documented evidence in the patient's chart, drafts a prior authorization letter with verified citations, and gates everything behind two mandatory human approvals before a clinician downloads a Word document and submits it themselves.**

Built with LangGraph, Anthropic Claude, and Streamlit. Deployable locally in minutes or to Railway with a Dockerfile and `railway.toml` that are already included.

---

## The Problem This Solves

Prior authorization (PA) is the gatekeeping step before most specialty therapies, advanced imaging, durable medical equipment, and many surgical procedures. Before a payer will cover a treatment, the physician's office must:

1. Look up the payer's specific medical policy for that therapy
2. Find documentation in the patient's chart that satisfies each coverage criterion
3. Draft a letter citing exactly where in the chart that evidence lives
4. Submit it through a portal or by fax — then wait

**The problem is the volume and the mapping.** Surveys by the AMA and AHA consistently show physicians spend roughly **13 hours per week** on prior authorization — close to two full working days. And the most common reason a PA gets denied isn't medical disagreement. It's **incomplete documentation**: the evidence was in the chart, the staff just didn't know to cite it, or cited it imprecisely.

The typical prior authorization letter looks like this:

> *"Patient has a diagnosis of moderate-to-severe psoriasis and has failed prior systemic therapy. Please approve Plaquemab."*

What the payer's policy actually requires:

- PASI score ≥ 12, documented within 90 days
- Body surface area ≥ 10%, documented within 90 days
- Trial of two systemic therapies (specific agents), including duration
- Tuberculosis screening within 6 months
- No contraindications per label

A medical assistant working through this manually is looking at a 200-page chart trying to find four specific data points, format them correctly, and write a persuasive letter — for every PA request that week. It's high-stakes, time-consuming, and error-prone.

---

## Why This Was Built

This project demonstrates what a **responsible** AI agent for a regulated clinical workflow looks like. The goal is not to automate the decision — payer decisions are the payer's responsibility. The goal is to eliminate the documentation-mapping toil between "the physician has decided this patient needs therapy X" and "a complete, accurate PA letter is ready for the clinician to review and submit."

The architecture makes several deliberate choices that matter in healthcare:

- **The LLM extracts and evaluates. Python decides.** The go/no-go routing decision is deterministic code over the structured evidence map — not an LLM judgment call.
- **Citations are verified deterministically.** Every quote in the draft must resolve to a real chart entry. Fabricated evidence is caught and the agent redrafts.
- **No auto-submission.** The output is a `.docx` the clinician downloads and submits themselves. The agent removes toil; it does not remove clinician authority.
- **Two human approvals are mandatory.** The graph cannot exit without them.
- **PHI stays out of logs.** HIPAA Safe Harbor redaction runs before anything touches the audit log.

---

## How It Works

The agent is built as a **LangGraph graph** — a directed graph where each node is a Python function and the edges represent routing decisions. Here's the full flow:

```
intake
  │  (load patient chart, warm vector retriever)
  ▼
policy
  │  (LLM reads payer policy → extracts criteria as structured Pydantic objects)
  │
  │  ← Send API fan-out: one parallel evaluator per criterion →
  ▼
evaluate_criterion × N          (all run in parallel)
  │  (each: retrieve relevant chart evidence, LLM evaluates met/not met/partial)
  ▼
reduce
  │  (assemble EvidenceMap — all criterion results in one place)
  ▼
decision_rationale
  │  (LLM writes a one-paragraph summary of the overall evidence picture)
  │
  │  ← deterministic Python decision gate →
  ├──► all required criteria met ─────────────────────────────► draft_letter
  └──► any required criterion not met or partial ──────────► pre_draft_review
                                                                    │
                                                           INTERRUPT — clinician
                                                           sees the evidence gap
                                                           and decides to proceed
                                                           or close the case
                                                                    ▼
                                                               draft_letter
                                                                    │
draft_letter                                                        │
  │  (LLM writes the PA letter using [entry_id] citation format)   │
  ◄───────────────────────────────────────────────────────────────►│
  ▼
verify_citations
  │  (deterministic: every [entry_id] citation must resolve to a real chart
  │   entry; the cited quote must appear in that entry's text)
  │
  ├──► all citations verified ──────────────────────────────► render_letter
  ├──► failed citations, cycles remaining ─────────────────► draft_letter (redraft)
  └──► verifier budget exceeded ───────────────────────────► pre_draft_review
  ▼
render_letter
  │  (python-docx: letterhead, sections, evidence-map table, signature block)
  ▼
final_approval                   ← INTERRUPT — mandatory on every case
  │  (clinician reviews the rendered letter; approves, rejects, or requests edits)
  ▼
finalize → END
  (clinician downloads .docx and submits to payer themselves)
```

### Key design decisions

**Map-reduce parallelism.** Policy criteria are the "plan" — LangGraph's `Send` API fans out one evaluator per criterion in parallel, then `reduce` reassembles them. A policy with 5 criteria runs 5 evaluators simultaneously rather than sequentially.

**Two-layer citation defense.** First, the drafter prompt disciplines the LLM to use bracketed `[entry_id]` citations only. Second, the deterministic verifier checks every citation against actual chart text — substring match with an 80%-of-words tolerance for minor LLM rewording. If a citation fails, the agent redrafts (up to `MAX_VERIFIER_CYCLES` times).

**Dual-corpus RAG.** Two separate ChromaDB collections: one for payer policies (shared, filtered by `payer_id`) and one per patient chart (scoped strictly to that patient — cross-patient retrieval is architecturally impossible).

**Structured output everywhere.** Every LLM call uses `.with_structured_output(PydanticModel)`. The LLM never returns free text that needs string parsing. This keeps downstream code deterministic.

---

## What the Demo Looks Like

The Streamlit UI has two panes:

**Left — Clinician view:** Select a patient and payer, enter the therapy and clinical rationale, and submit. At interrupt points, review cards appear here for the clinician to make decisions. At the end, a download button delivers the `.docx`.

**Right — Operator/reasoning trace:** Every node that ran, what it decided, the evidence map table (criterion × met/not met/partial × chart citations), verifier results, and audit log entries.

### Sample scenarios included

| Scenario | What it demonstrates |
|---|---|
| Oncology — Xelodix | All required criteria met; alternative criterion C5a (prior FOLFOX failure) satisfied; clean path to draft → verify → final approval |
| Imaging — MRI brain | Criterion C2 (prior CT or documented contraindication) not met; decision gate routes to pre-draft clinician review |
| Specialty biologic — Plaquemab | PASI, BSA, TB screening met; criterion C4 (two failed systemic therapies) partial — only methotrexate documented; routes to clinician review |
| DME — CPAP | Pathway A (AHI ≥ 15) not met but Pathway B (AHI 5–14 + hypertension comorbidity) met; agent identifies alternative pathway and proceeds to draft |

---

## Architecture

### File map

| Component | File | What it does |
|---|---|---|
| **Graph wiring** | `src/agent/graph.py` | Assembles the LangGraph, sets two HITL interrupt points, configures MemorySaver checkpointer |
| **Node functions** | `src/agent/nodes.py` | One Python function per graph node; includes `Send` fan-out and deterministic decision gate |
| **Typed state** | `src/agent/state.py` | `AgentState` TypedDict — shared across all nodes; `operator.add` fields handle parallel writes safely |
| **Citation verifier** | `src/agent/verifier.py` | Deterministic substring + 80%-words match; rejects fabricated quotes before clinician sees the draft |
| **Prompts** | `src/agent/prompts.py` | System prompts for criteria extractor, evidence evaluator, decision rationale, letter drafter |
| **Policy retriever** | `src/tools/policy_retriever.py` | ChromaDB over all payer policies, filtered by `payer_id` at query time |
| **Chart retriever** | `src/tools/chart_retriever.py` | ChromaDB scoped to one patient; per-patient isolation is enforced at the collection level |
| **Letter writer** | `src/tools/letter_writer.py` | `python-docx` renderer: letterhead, Medical Necessity sections, evidence-map table, signature block |
| **PHI redaction** | `src/utils/phi.py` | HIPAA Safe Harbor: drops 18 identifier categories, collapses dates to year-only |
| **Audit log** | `src/tools/audit_log.py` | PHI-redacted JSONL, one row per agent decision; ready to stream to a SIEM |
| **Domain models** | `src/models/*.py` | Pydantic: `Policy`, `Criterion`, `PatientChart`, `EvidenceMap`, `CriterionEvaluation`, `PALetter` |
| **Config** | `src/config.py` | All environment-driven settings in one place; constants like `MIN_EVIDENCE_CONFIDENCE` and `MAX_VERIFIER_CYCLES` |
| **UI** | `app.py` | Streamlit two-pane: clinician form + reasoning trace + two HITL panels + `.docx` download |

### Technology stack

| Layer | Technology |
|---|---|
| Agent orchestration | [LangGraph](https://github.com/langchain-ai/langgraph) (`Send` fan-out, MemorySaver, `interrupt_before`) |
| LLM | Anthropic Claude (via `langchain-anthropic`) |
| Vector retrieval | ChromaDB with ONNX MiniLM embedder (offline-capable, no external service) |
| Document rendering | `python-docx` |
| Frontend | Streamlit |
| Tests | pytest |
| Configuration | python-dotenv (12-factor) |
| Container | Docker (multi-stage, non-root) |
| Deployment | Railway (`Dockerfile` + `railway.toml`) |

---

## Quick Start — Local

### Prerequisites

- Python 3.11 or 3.12
- An [Anthropic API key](https://console.anthropic.com/) (sign up → API Keys)
- Git

### Steps

```bash
# 1. Clone the repo
git clone https://github.com/virtualryder/prior-authorization-agent.git
cd prior-authorization-agent

# 2. Create a virtual environment
python -m venv .venv

# Activate it:
source .venv/bin/activate          # macOS / Linux
.venv\Scripts\activate             # Windows (Command Prompt)
.venv\Scripts\Activate.ps1         # Windows (PowerShell)

# 3. Install dependencies
pip install -r requirements.txt

# 4. Set your API key
cp .env.example .env
# Open .env in any text editor and set:
# ANTHROPIC_API_KEY=sk-ant-...

# 5. Run
streamlit run app.py
```

Open `http://localhost:8501`. Use the **"Try a sample PA request"** dropdown to load one of the four canned scenarios.

> **No API key yet?** The deterministic test suites run without one:
> ```bash
> pytest tests/test_phi.py tests/test_models.py tests/test_verifier.py tests/test_retrievers.py -v
> ```

---

## Deploy to Railway

The project includes a production-ready `Dockerfile` (multi-stage, non-root) and `railway.toml` — no Railway-specific configuration to write by hand.

### Steps

1. Push this repo to your GitHub account (fork it, or push your own copy).
2. Go to [railway.app](https://railway.app) → **New Project** → **Deploy from GitHub repo** → select the repo.
3. In the service's **Variables** tab, add:

   | Variable | Required | Value |
   |---|---|---|
   | `ANTHROPIC_API_KEY` | Yes | Your Anthropic API key |
   | `ANTHROPIC_MODEL` | No | Defaults to `claude-sonnet-4-5-20250929` |
   | `PROVIDER_ORG_NAME` | No | Your organization name (letterhead) |
   | `PROVIDER_ORG_PHONE` | No | Your org phone (letterhead) |
   | `PROVIDER_ORG_FAX` | No | Your org fax (letterhead) |
   | `PROVIDER_ORG_NPI` | No | Your NPI number (letterhead) |
   | `LANGSMITH_API_KEY` | No | For LangSmith tracing — confirm BAA before enabling on real PHI |
   | `LANGSMITH_PROJECT` | No | LangSmith project name |
   | `LANGSMITH_TRACING` | No | Set to `true` to enable |

4. In **Settings → Volumes**, create a volume mounted at `/data`. This persists audit logs and rendered letters across redeploys.
5. Click **Deploy**. Railway builds the Docker image (ONNX embedder is pre-warmed at build time — no cold-start download) and gives you a public URL.

### Run the Docker image locally

```bash
docker build -t prior-auth-agent .

docker run --rm -p 8501:8501 \
  -e ANTHROPIC_API_KEY=your-key-here \
  -v $(pwd)/data/audit:/data/audit \
  -v $(pwd)/data/output:/data/output \
  prior-auth-agent
```

---

## Running Tests

```bash
# No API key needed — all deterministic
pytest tests/test_phi.py tests/test_models.py tests/test_verifier.py tests/test_retrievers.py -v

# End-to-end graph test (requires ANTHROPIC_API_KEY)
pytest tests/test_graph.py -v

# Everything
pytest -v
```

---

## Customizing for Your Environment

Most customization requires only editing data files or a few lines of config — no agent code changes needed.

### Add a real payer policy

Drop a Markdown file into `data/policies/`. Name it `{payer_id}.md` — that `payer_id` is what you pass in the PA request. The policy retriever automatically indexes new files at startup.

A policy file should use `##` headings for each major section so the retriever can chunk it correctly:

```markdown
# Horizon Health — Xelodix (capecitabine analog) Medical Policy

## Coverage Criteria

### Required Criteria (all must be met)
- Criterion C1: Confirmed diagnosis of...
- Criterion C2: ECOG performance status...

## Alternative Pathways
...
```

### Add a real patient chart

The chart retriever expects a `PatientChart` Pydantic object (`src/models/chart.py`). To connect a real EHR:

1. Pull patient data from your FHIR R4 endpoint using any FHIR client (`fhirclient`, `fhir.resources`, or a raw `requests` call)
2. Map the FHIR resources to the project's models:

```python
from src.models.chart import PatientChart, Patient, Condition, LabResult

chart = PatientChart(
    patient=Patient(
        patient_id="MRN-100001",
        name="[PHI — redacted in logs]",
        date_of_birth="1965-03-15",
        gender="female",
    ),
    conditions=[
        Condition(
            condition_id="cond-001",
            icd10_code="L40.0",
            description="Plaque psoriasis, moderate-to-severe",
            onset_date="2021-06-01",
            status="active",
        )
    ],
    lab_results=[...],
    medications=[...],
    # ...
)
```

3. Pass the chart to the agent's initial state — no other changes needed.

### Add a new coverage criterion type

Criteria are extracted from the policy text by an LLM into `Criterion` Pydantic objects. If your payer uses non-standard language (e.g., "pre-certification requirements" instead of "required criteria"), update the criteria-extraction prompt in `src/agent/prompts.py` to recognize your payer's terminology.

### Adjust the decision gate

The routing logic in `src/agent/nodes.py` (`_decide_route` function) is plain Python. It reads the `EvidenceMap` and decides whether to go straight to draft or route to pre-draft review. Adjust the confidence thresholds or the logic for alternative criteria groups here:

```python
def _decide_route(evidence_map: EvidenceMap) -> str:
    required_met = all(
        e.status == "met"
        for e in evidence_map.evaluations
        if e.criterion.required
    )
    if required_met:
        return "draft"
    return "pre_draft_review"
```

### Tune the verifier

`MAX_VERIFIER_CYCLES` in `src/config.py` controls how many redraft attempts the agent makes before escalating to a human. Default is 2. `MIN_EVIDENCE_CONFIDENCE` (default 0.70) is the threshold below which a criterion evaluation is treated as "uncertain" rather than "not met."

### Change letterhead / organization info

Set environment variables — no code changes needed:

```
PROVIDER_ORG_NAME=Northshore Oncology Associates
PROVIDER_ORG_PHONE=(617) 555-0100
PROVIDER_ORG_FAX=(617) 555-0101
PROVIDER_ORG_NPI=1234567890
```

These flow into the `python-docx` letter renderer automatically.

### Switch the LLM provider

Replace `ChatAnthropic` in `src/agent/nodes.py` with any LangChain chat model. The structured output binding works the same across providers:

```python
# Current (Anthropic):
from langchain_anthropic import ChatAnthropic
llm = ChatAnthropic(model=settings.anthropic_model)

# OpenAI:
from langchain_openai import ChatOpenAI
llm = ChatOpenAI(model="gpt-4o")

# AWS Bedrock (HIPAA-eligible with BAA):
from langchain_aws import ChatBedrock
llm = ChatBedrock(model_id="anthropic.claude-3-5-sonnet-20241022-v2:0")
```

---

## New to Agentic AI? Start Here.

If this is one of your first LangGraph projects, here are the key concepts before you read the code:

**State** — Every node in the graph shares a single Python dict called `AgentState` (`src/agent/state.py`). Think of it as the memory for one PA request. Each node reads from it and writes partial updates back. Fields marked `operator.add` accumulate additions safely across parallel nodes — this is how the parallel criterion evaluators all write their results without overwriting each other.

**Nodes** — Each box in the diagram above is a Python function. It takes the current state, does one thing, and returns a partial state update. Nodes don't call each other directly — LangGraph decides what runs next based on the edges.

**Edges** — Arrows between nodes. Unconditional edges always go to the same next node. Conditional edges call a routing function that returns a string (e.g., `"draft"` or `"pre_draft_review"`) and LangGraph routes accordingly.

**Send (map-reduce)** — Instead of a single edge, `dispatch_evaluators` uses LangGraph's `Send` API to fan out *N* parallel tasks — one per coverage criterion. This is the "map" step. The `reduce` node waits for all of them to finish and assembles the results. This is how the agent evaluates 5 policy criteria simultaneously rather than one at a time.

**Checkpointing** — LangGraph can save the graph's state to memory (or a database) between steps. This is what enables the HITL interrupts: the graph pauses, saves state, and resumes later when the human submits a decision.

**Interrupt** — `interrupt_before=["pre_draft_review", "final_approval"]` tells LangGraph to pause *before* those nodes run. The Streamlit app calls `graph.update_state()` with the human's decision, then `graph.invoke(None, config)` to resume from where it stopped.

**Structured output** — Instead of asking the LLM to return text and parsing it, every LLM call is bound to a Pydantic model with `.with_structured_output(MyModel)`. The LLM returns a validated Python object. No regex, no string parsing, no hallucinated field names.

**Programmatic use** (if you want to use this without the Streamlit UI):

```python
from src.agent.graph import build_graph
from src.models.pa_letter import TherapyRequest

graph = build_graph(use_checkpointer=True)
config = {"configurable": {"thread_id": "case-001"}}

# Submit the request
graph.invoke(
    {
        "request": TherapyRequest(
            therapy_name="Plaquemab",
            indication="Moderate-to-severe plaque psoriasis",
            indication_codes=["L40.0"],
            patient_id="MRN-100003",
            payer_id="meridian_specialty_plaquemab",
            prescribing_provider="Dr. Chen, MD",
            clinical_rationale="Failed methotrexate; PASI 18",
        )
    },
    config=config,
)

# The graph is now paused at an interrupt
# Check which interrupt:
snap = graph.get_state(config)
print(snap.next)  # e.g., ('pre_draft_review',)

# Inject the human's decision and resume:
graph.update_state(config, {"review_decision": "approved"}, as_node="pre_draft_review")
graph.invoke(None, config=config)

# Eventually pauses at final_approval — same pattern
graph.update_state(config, {"final_decision": "approved"}, as_node="final_approval")
graph.invoke(None, config=config)

# Get the final state
final = graph.get_state(config).values
print(final["letter_docx"])  # bytes — write to a .docx file
```

---

## Security and Compliance Notes

PA involves PHI. The design choices below reflect that.

**Least-privilege LLM scope.** The LLM classifies, extracts, evaluates, and drafts. It does not call tools, query databases, write to the CRM, or submit to a payer. All tool calls happen in Python from the graph layer.

**Deterministic citation verification.** Every `[entry_id]` citation in the draft resolves to a real chart entry, and the cited text must appear in that entry (whitespace-normalized, with 80%-of-words tolerance for minor rewording). LLM-fabricated citations are caught before the clinician ever sees the draft.

**HIPAA Safe Harbor PHI redaction.** Everything written to the audit log flows through `src/utils/phi.py`, which drops all 18 HIPAA Safe Harbor identifier categories and collapses dates to year-only. The audit log never contains a full chart or letter draft.

**Two mandatory HITL gates.**
- *Pre-draft review*: triggers automatically when required criteria are not fully met. The clinician sees the evidence gap before any drafting work is done.
- *Final approval*: required on every case, no exceptions. The graph cannot advance past `final_approval` without an explicit human decision.

**Patient isolation.** The chart retriever creates a per-patient ChromaDB collection. Cross-patient retrieval is architecturally impossible — not just discouraged by a filter.

**No auto-submission.** The output is a `.docx` the clinician downloads and submits via their existing payer portal or fax workflow.

**Bounded verifier loop.** `MAX_VERIFIER_CYCLES` caps the redraft cycle. If the agent cannot produce a verifiable draft within the budget, the case escalates to the clinician instead of looping indefinitely.

**LangSmith disclaimer.** Tracing is supported but disabled by default. Do not enable it on real PHI without confirming your BAA covers the data.

**This is a demonstration project.** The patient data is entirely synthetic. The payer policies are fictional. No real PHI or proprietary policy documents are present.

---

## Repository Structure

```
prior-authorization-agent/
├── app.py                              # Streamlit UI (two-pane + HITL panels + .docx download)
├── requirements.txt
├── .env.example                        # Copy to .env and set ANTHROPIC_API_KEY
├── .gitignore
├── Dockerfile                          # Multi-stage build, non-root user, pre-warmed embedder
├── .dockerignore
├── railway.toml                        # Railway deployment config
├── .streamlit/config.toml              # Streamlit server settings for Railway
├── src/
│   ├── config.py                       # All settings from environment variables
│   ├── agent/
│   │   ├── state.py                    # AgentState TypedDict
│   │   ├── nodes.py                    # All node functions + Send fan-out + decision gate
│   │   ├── graph.py                    # Graph assembly + interrupt configuration
│   │   ├── verifier.py                 # Deterministic citation verifier
│   │   └── prompts.py                  # System prompts for each LLM-backed node
│   ├── tools/
│   │   ├── policy_retriever.py         # ChromaDB over payer policies
│   │   ├── chart_retriever.py          # ChromaDB scoped to one patient
│   │   ├── letter_writer.py            # python-docx renderer
│   │   └── audit_log.py                # PHI-redacted JSONL audit trail
│   ├── models/
│   │   ├── policy.py                   # Policy + Criterion Pydantic models
│   │   ├── chart.py                    # FHIR-shaped PatientChart model
│   │   └── pa_letter.py                # PALetter, EvidenceMap, CriterionEvaluation
│   └── utils/
│       └── phi.py                      # HIPAA Safe Harbor PHI redaction
├── data/
│   ├── policies/                       # Fictional payer policy Markdown files
│   │   ├── horizon_health_xelodix.md
│   │   ├── unity_blue_brain_mri.md
│   │   ├── meridian_specialty_plaquemab.md
│   │   └── apex_health_cpap.md
│   ├── patients/                       # Synthetic FHIR-shaped patient charts (JSON)
│   │   ├── patient_001_oncology.json
│   │   ├── patient_002_imaging.json
│   │   ├── patient_003_psoriasis.json
│   │   └── patient_004_cpap.json
│   └── sample_requests/
│       └── sample_requests.json        # Canned PA requests for the UI demo dropdown
├── tests/
│   ├── test_phi.py                     # PHI redaction tests — no API key needed
│   ├── test_models.py                  # Pydantic model tests — no API key needed
│   ├── test_verifier.py                # Citation verifier tests — no API key needed
│   ├── test_retrievers.py              # Retriever tests — no API key needed
│   └── test_graph.py                   # End-to-end graph tests (skipped without key)
├── docs/
│   ├── architecture.md                 # Design goals and architectural rationale
│   └── agent_workflow.md               # Node-by-node reference documentation
└── diagrams/
    └── architecture.md                 # Mermaid flowcharts
```

---

## Future Enhancements

- **Denial-appeal workflow.** A second LangGraph branch takes a payer denial letter + the original PA and drafts an appeal citing additional evidence. Roughly doubles the value for a real practice with modest additional agent code.
- **FHIR R4 ingestion.** Direct read from an EHR FHIR endpoint behind the same `PatientChart` model — no agent code changes.
- **Payer-specific prompt overlays.** Some payers respond better to particular phrasing or section structure; per-payer prompt configuration in `prompts.py`.
- **Predictive denial risk.** Score the evidence map for likelihood of denial based on historical approval data; surface the risk score to the clinician before they decide whether to proceed.
- **Multimodal evidence.** Vision model extracts features from uploaded pathology slides, dermatology photos, or radiology images and includes them as chart evidence.
- **Cost-of-PA dashboard.** Per-payer time-to-decision and approval-rate tracking from the audit log — surfaces practice-level PA performance over time.

---

## License

MIT. Fictional payer policies and synthetic patient data are included under the same license. No real patient data or proprietary payer policy documents are present in this repository.

---

*Part of the [LangGraph Agentic Application Portfolio](https://github.com/virtualryder)*
