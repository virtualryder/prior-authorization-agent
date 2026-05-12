# Architecture Diagrams

## Agent graph (Mermaid)

```mermaid
flowchart TD
    START([Clinician submits PA request]) --> intake[intake_node<br/>load chart, warm retriever]

    intake --> policy[policy_node<br/>LLM: extract Policy → Pydantic]

    policy -- Send fan-out --> eval[evaluate_criterion × N<br/>parallel LLM evaluators]

    eval --> reduce[reduce_node<br/>assemble EvidenceMap<br/>+ deterministic decision route]

    reduce --> rationale[decision_rationale_node<br/>LLM short summary]

    rationale -->|route = draft| draft[draft_letter_node<br/>LLM: PALetter via Pydantic]
    rationale -->|route = review_first / deny_first| prereview{{pre_draft_review<br/>INTERRUPT}}

    prereview -->|approved / edit| draft
    prereview -->|rejected| finalize[finalize_node]

    draft --> verify[verify_citations_node<br/>DETERMINISTIC]

    verify -->|all citations supported| render[render_letter_node<br/>python-docx → .docx]
    verify -->|cycle < MAX, redraft| draft
    verify -->|cycle ≥ MAX, fallback| prereview

    render --> final{{final_approval<br/>INTERRUPT — mandatory}}
    final --> finalize
    finalize --> END_F([END — clinician downloads .docx])

    classDef llm fill:#dbeafe,stroke:#2563eb,color:#1e3a8a
    classDef tool fill:#dcfce7,stroke:#16a34a,color:#14532d
    classDef terminal fill:#fef3c7,stroke:#d97706,color:#78350f
    classDef interrupt fill:#fee2e2,stroke:#dc2626,color:#7f1d1d
    classDef determ fill:#e0e7ff,stroke:#4338ca,color:#312e81

    class policy,eval,rationale,draft llm
    class intake,render tool
    class reduce,verify determ
    class END_F,finalize terminal
    class prereview,final interrupt
```

## Layered system view (Mermaid)

```mermaid
flowchart TB
    subgraph Presentation
        UI[Streamlit UI<br/>request form + reasoning trace + HITL panels + .docx download]
    end

    subgraph Orchestration
        LG[LangGraph<br/>typed state, Send fan-out, checkpointer, interrupts]
    end

    subgraph Reasoning
        CRIT[Criteria extractor — Claude + Pydantic Policy]
        EVAL[Evidence evaluator × N — Claude + Pydantic Evaluation]
        DRAFT[Letter drafter — Claude + Pydantic PALetter]
        RAT[Decision-rationale writer — Claude]
    end

    subgraph Policy & Verification
        GATE[Decision gate _decide_route]
        VER[Citation verifier — deterministic]
        PHI[HIPAA Safe Harbor redactor]
    end

    subgraph Integration
        POLR[PolicyRetriever — Chroma → payer policy library]
        CHR[ChartRetriever — Chroma → EHR FHIR]
        LW[LetterWriter — python-docx → portal/fax]
        AUD[AuditLog — JSONL → SIEM]
    end

    UI <--> LG
    LG --> CRIT
    LG --> EVAL
    LG --> RAT
    LG --> DRAFT
    LG --> GATE
    LG --> VER
    LG --> PHI
    LG --> POLR
    LG --> CHR
    LG --> LW
    LG --> AUD
```

## Sequence — clean approval path (Mermaid)

```mermaid
sequenceDiagram
    autonumber
    actor Clin as Clinician
    participant UI as Streamlit
    participant G as LangGraph
    participant LLM as Claude
    participant Verifier as Verifier (deterministic)

    Clin->>UI: PA request (therapy, patient_id, payer_id)
    UI->>G: invoke(state)
    G->>G: intake_node
    G->>LLM: extract Policy (structured)
    LLM-->>G: Policy[criteria]
    par parallel — one per criterion
        G->>LLM: evaluate criterion 1
        LLM-->>G: CriterionEvaluation 1
    and
        G->>LLM: evaluate criterion 2
        LLM-->>G: CriterionEvaluation 2
    and
        G->>LLM: evaluate criterion N
        LLM-->>G: CriterionEvaluation N
    end
    G->>G: reduce → EvidenceMap
    Note over G: _decide_route → "draft"
    G->>LLM: draft letter (Pydantic PALetter)
    LLM-->>G: PALetter
    G->>Verifier: verify citations
    Verifier-->>G: passed=True
    G->>G: render_letter → .docx bytes
    G-->>UI: paused at final_approval
    UI-->>Clin: surface .docx preview + approve/reject
    Clin->>UI: approved
    UI->>G: resume(review={decision: approved})
    G-->>UI: finalize → final_message
    UI-->>Clin: download .docx
```

## Sequence — verifier loop catches fabricated citation

```mermaid
sequenceDiagram
    autonumber
    participant G as LangGraph
    participant LLM as Claude
    participant Verifier as Verifier (deterministic)

    G->>LLM: draft letter
    LLM-->>G: PALetter with citation [LAB-005] "BRAF V600E mutation"
    G->>Verifier: verify
    Verifier-->>G: passed=False<br/>LAB-005 says "KRAS G12D" — quote not found
    Note over G: cycle=1 < MAX_VERIFIER_CYCLES
    G->>LLM: redraft with corrective hint:<br/>do NOT cite [LAB-005] with that quote
    LLM-->>G: PALetter — citation now uses verbatim quote
    G->>Verifier: verify
    Verifier-->>G: passed=True
    G->>G: render → .docx
```

## Sequence — pre-draft review on missing required criterion

```mermaid
sequenceDiagram
    autonumber
    actor Clin as Clinician
    participant UI as Streamlit
    participant G as LangGraph

    Clin->>UI: MRI PA request (patient has no prior CT)
    UI->>G: invoke
    G->>G: intake → policy → evaluate × N → reduce
    Note over G: _decide_route → "review_first"<br/>C2 (prior CT or contraindication) not met
    G-->>UI: paused at pre_draft_review
    UI-->>Clin: surface evidence map + gap<br/>"Required C2 not met. Decide?"
    Clin->>UI: rejected (would need to order CT first)
    UI->>G: resume(review={decision: rejected})
    G->>G: finalize
    G-->>UI: final_message: "Rejected before drafting"
```
