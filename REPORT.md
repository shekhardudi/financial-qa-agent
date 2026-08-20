# ConvFinQA Report

This report presents the design, implementation, and evaluation of an LLM-based agent for the ConvFinQA dataset. The system answers multi-turn financial questions over semi-structured documents by maintaining conversational context, grounding responses in the source document, delegating numerical computation to a calculator tool, and producing structured, validated outputs.

Development followed an evaluation-driven workflow. Problem and data analysis informed the system design, while prompt and model improvements were validated through controlled experiments on a frozen 80-conversation held-out evaluation set (the "golden set"). Each iteration was driven by manual error analysis and accepted only when it improved targeted failure modes without introducing regressions.

The final prompt improved turn accuracy from **79.2%** to **84.9%** on GPT-4.1. A subsequent evaluation across five models selected **Claude Sonnet 5** as the preferred deployment model, achieving **86.3% turn accuracy**. The frozen configuration was then evaluated once on the untouched dev split, scoring **82.5% turn accuracy** — above the 2022 fine-tuned previous best model (68.9%) and approaching human-expert performance (89.4%).

## Contents

- [Method](#method) — end-to-end development workflow
- [Problem Understanding](#problem-understanding)
- [Data Analysis](#data-analysis)
- [Design Decisions](#design-decisions)
- [Prompt Evolution](#prompt-evolution)
- [Error Analysis](#error-analysis)
- [Final Prompt Selection](#final-prompt-selection)
- [Model Evaluation](#model-evaluation)
- [Final Model Selection](#final-model-selection)
- [Final Results](#final-results)
- [Future Work](#future-work)
- [AI Tool Disclosure](#ai-tool-disclosure)

## Method

### Approach Overview:

```mermaid
%%{init: {'themeVariables': {'fontSize': '10px'}, 'flowchart': {'curve': 'basis', 'nodeSpacing': 18, 'rankSpacing': 18, 'padding': 6, 'useMaxWidth': true}}}%%

flowchart TB
 subgraph Pre["Evaluation Setup — established before iteration"]
    direction TB
        F0["Create Golden Set from TRAIN split<br>(n=80, frozen)"]
        F1["Create Versioned Prompts (v1, v2, v3...)"]
        F2["Capture Traces and Evaluation Artifacts"]
  end
 subgraph Loop["Continuous Improvement Loop"]
    direction TB
        L1["Evaluate on Golden Set"]
        L2["Analyse Failures and Identify Root Causes"]
        L3["Implement Targeted Change<br>e.g. grounding rule, prompt update, model change"]
        L4{"Accept Change?"}
        L5["Accept — integrate improvement"]
        L6["Reject — revert change"]
        L7["Record Result in Prompt Evolution Log"]
        L8{"Performance Plateau?<br>no further improvement"}
  end
    A["Problem Understanding"] --> B["Analyse Data"]
    B --> C["Design Decisions"]
    C --> D["Build Working Solution"]
    D --> S["Smoke Test on Small Sample<br>(n=20, throwaway)"]
    S --> F0
    F0 --> F1
    F1 --> F2
    F2 --> L1
    L1 --> L2
    L2 --> L3
    L3 --> L4
    L4 -- Accept --> L5
    L5 --> L7
    L4 -- Reject --> L6
    L6 --> L7
    L7 --> L8
    L8 -- No, continue improving --> L1
    L8 -- Yes, stop iteration --> X["Freeze Final Prompt and Model"]
    X --> Y["Evaluate ONCE on Untouched DEV Set"]
    Y --> Z["Generate Final Results and Report"]

    classDef pipeline fill:#dbeafe,stroke:#2563eb,stroke-width:2px,color:#1e3a8a
    classDef evalStep fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#14532d
    classDef loopStep fill:#ede9fe,stroke:#7c3aed,stroke-width:2px,color:#4c1d95
    classDef decision fill:#ffedd5,stroke:#ea580c,stroke-width:2px,color:#7c2d12
    classDef finalStep fill:#e2e8f0,stroke:#475569,stroke-width:2px,color:#1e293b

    class A,B,C,D,S pipeline
    class F0,F1,F2 evalStep
    class L1,L2,L3,L5,L6,L7 loopStep
    class L4,L8 decision
    class X,Z finalStep

    style Y fill:#f9e79f,stroke:#b7950b,stroke-width:3px,color:#000000
```

## Problem Understanding

Before implementing the solution, the problem was analysed to understand the task requirements, conversational behaviour, limitations of existing approaches, and the key challenges that the system would need to address.

### Key Findings

1. We're building an LLM-driven prototype that answers multi-turn conversational questions requiring multi-hop numerical reasoning over semi-structured financial documents (text + tables), using the ConvFinQA dataset.

2. Financial analysts typically ask a sequence of related questions rather than a single complex query. Each answer provides context for subsequent questions.

3. The system must answer every turn of that conversation, given:
   - **A financial document** — narrative text before and after a data table (`pre_text`, `table`, `post_text`).
   - **The conversation so far** — the previous questions *and* answers.

4. Three things make this challenging:

   | Challenge | Why it's hard |
   |---|---|
   | **Numerical reasoning** | Answers usually aren't in the document verbatim — they must be *computed* (differences, ratios, percentage changes) from values that are. |
   | **Conversational state** | "What is the difference?" is meaningless in isolation. The model must resolve *difference of what?* from turns 1–2. The paper shows accuracy degrades on later turns precisely because these reference chains grow. |
   | **Semi-structured data** | The right numbers usually live in a table with year columns and metric rows; the model must select the right cell and know the table's units/scale. |

  > [!NOTE]
  > An error at turn *k* usually corrupts every turn after it i.e. a subsequent turn is very unlikely to be correct. **Correct turn/state handling is therefore the single most important design constraint**

## Data Analysis

The dataset was analysed to understand its structure, document lengths, reasoning operations, conversation patterns, and potential sources of noise.

### Key Findings

1. 3,037 train / 421 dev; 2–9 turns, median 4; worst-case cumulative context (full doc resent every turn) ≈ 20K tokens, ~13K typical at 9 turns.
2. Documents are 1–3K tokens.
3. Turn programs use 4 operations (subtract/divide/add/multiply ≈ 99.7%).
4. Two Conversation types:
   - Type I (simple) — one multi-hop question decomposed into single-step turns. One reasoning chain.
   - Type II (hybrid) — two multi-hop questions about the same report, interleaved. The conversation changes topic midway.
5. The data is noisy — OCR-mangled tables in a few instances (a value as a row label), typos in questions ("2014" for "may 31 2004"), occasional wrong dialogue signs.

## Design Decisions

Based on the problem and data analysis, the following design decisions were made to address the key challenges of conversational agent.

### 1. Full Document Context in Prompt

The complete financial document is included in the prompt rather than using a separate retrieval pipeline.

**Rationale:**
Documents in this dataset are small, typically 1–3K tokens, well within any modern context window. Retrieval exists to solve a fitting problem; there is no fitting problem here, so adding a retriever would only introduce a chance of leaving out the exact cell a question needs.

**Trade-off**: This is a deliberate cost for correctness trade-off.
But the data shows that cost is small and bounded — conversations run at most 9 turns, so even with the full document resent every turn, the worst observed conversation stays around 20K cumulative tokens (~13K typical at that length).

---

### 2. Preserve Complete, Untruncated History

The system maintains an append-only message history for each conversation — nothing is summarised, truncated, or compacted.

**Rationale:**
Many questions depend on previous turns (e.g., "that value" or "the difference"). Since conversational state is the primary failure mode in this task, preserving the original conversation verbatim was treated as a key design requirement: the benchmark's nine-turn maximum fits comfortably within the context window, so there is no size pressure forcing a lossy strategy that could remove information later turns need to resolve references.

---

### 3. Agent Framework Selection

PydanticAI was selected as the agent framework.

**Rationale:**
It provides structured outputs, validation retries, native tool calling, and support for multiple model providers through a consistent interface.

> [!NOTE]
> A custom agent loop was initially considered for transparency and control. However, the additional requirements around retries, observability, and multi-provider support made using an existing framework more practical.

---

### 4. Single Calculator Tool for Numerical Reasoning

A single calculator tool was implemented that accepts complete mathematical expressions (e.g., `(206588-181001)/181001`) using safe AST evaluation instead of Python `eval`.

**Rationale:**
A single expression-based tool avoids unnecessary intermediate reasoning steps. Using separate tools such as `add(a,b)` or `subtract(a,b)` would require additional model calls and force the model to repeatedly copy intermediate values, increasing the risk of numerical errors.

A custom DSL approach was not used because it was primarily designed as a workaround for earlier model limitations before reliable tool calling was available. A code interpreter was also considered unnecessary given that the task only requires four basic arithmetic operations.

---

### 5. Structured Output Generation

The model output is constrained to a structured schema containing:

- Reasoning
- Final value
- Unit

**Rationale:**
Structured outputs remove the need to parse free-form responses and provide a reliable interface between the model and evaluation pipeline.

---

### 6. Provider-Specific Output Handling

Output generation is configured based on the selected model provider.

**Rationale:**
OpenAI and Anthropic models support tool-forced structured output, while some models such as DeepSeek require prompted structured output due to limitations with forced tool selection during reasoning mode. The selected mechanism is automatically configured and recorded in evaluation artifacts.

---

### 7. Production-Oriented Architecture

The core agent architecture is independent of the benchmark dataset and is built around clear interfaces so production capabilities can be added by introducing new implementations, not by modifying the core system.

The agent operates only on:

- Document (`pre_text`, `table`, `post_text`)
- Conversation identifier

Benchmark-specific information such as dialogues and evaluation logic exists only within the data and evaluation layers.

**Rationale:**
This separation keeps the system reusable and allows integration with real-world financial document sources without modifying the core agent logic. Additional complexity — interfaces instead of direct implementations — was introduced only where there was a clear future requirement:

- **Data Storage (read and write):** Evaluation results are written through a `ResultStore` interface (JSON now, a database later). Documents are currently read from a single local JSON file; production would introduce an equivalent read-side interface without changing the agent logic.
- **Context Retrieval:** Document context is accessed through a `ContextProvider` interface. Retrieval can be added in the future if documents exceed the model context window, without changing the agent logic.
- **Model Providers:** Model access is abstracted through PydanticAI's model interface, allowing switching between cloud APIs and local models through configuration changes.

---

### 8. Evaluation-Driven Development with Prompt Versioning and Model Selection

The development process follows the evaluate → analyse → change → re-evaluate → accept/reject loop shown in the Method diagram above, applied to both prompt and model changes. Prompts are stored as immutable, versioned files (`v1`, `v2`, `v3`, etc.) and every comparison runs against the same fixed golden set, so differences are attributable only to the change under test.

**Rationale:**
Aggregate accuracy alone doesn't show whether a change actually helped — two versions can score the same while failing on different examples. Comparing failures at the individual turn level distinguishes random noise from systematic issues, and rejected changes are recorded too, so unsuccessful approaches aren't retried.

Model selection follows the same principle: development iterates on a cost-efficient model, successful prompts are validated on the primary model, and frontier models are evaluated on the golden set to estimate the achievable performance range. The dev set is touched exactly once, after the loop has stabilised, so it remains an unbiased final check rather than part of the optimisation process.

---

### 9. Key-Free Testing Strategy

The test suite (12 files, ~770 lines covering the agent, conversation runner, resilience, prompts, golden set, evaluation, matcher, and data loading) runs without any API keys or live model calls, using PydanticAI's `FunctionModel` to script exact request/response sequences in place of a real LLM.

**Rationale:**
Tests that depend on API keys or network calls don't run safely in CI without secrets, cost money on every run, and produce non-deterministic results. Scripting the model's responses with `FunctionModel` makes the whole suite fast, deterministic, and free to run — real model calls are reserved for actual evaluation runs, where they're measuring something a test can't: model quality itself.

---

## Prompt Evolution (using evaluation and analysis)

Prompt development followed an iterative evaluation process. Each version introduced a small set of targeted improvements based on manual review of failures from the previous version. Every iteration was evaluated on the same frozen **80-conversation (284-turn) golden set**, ensuring that performance differences were attributable only to prompt changes.

*Turn accuracy* = share of individual turns matching gold. *Conversation accuracy* = share of conversations with every turn correct — the stricter metric, since one wrong turn fails the whole conversation.

| Version | Key Improvements | Turn Accuracy | Conversation Accuracy | Outcome |
| --- | --- | ---: | ---: | --- |
| **v1** | Baseline prompt with document grounding, conversation history, and calculator tool integration. | 79.2% | 70.0% | Baseline |
| **v2** | Better handling of follow-up questions, more accurate table lookups, improved period comparisons, and better interpretation of negative values. | 81.7% | 73.8% | Improved |
| **v3** | Better handling of scaled values (e.g., "$15.5 billion"), improved extraction from sensitivity tables, and more robust fallback behaviour. | **84.9%** | **75.0%** | **Selected** |
| **v4** | Few-shot worked examples from the train split demonstrating sign and follow-up conventions. | 84.9% | 75.0% | Not adopted (budget models only) |

All experiments used **GPT-4.1** and the same frozen evaluation set, allowing each version to be compared fairly.

---

### Error Analysis

Automatic error labels were used to compare prompt versions consistently, while every failed prediction was also manually reviewed to identify the underlying cause.

#### Error Distribution

| Error Type | v1 | v2 | v3 | v4 |
| --- | ---: | ---: | ---: | ---: |
| Calculation | 35 | 28 | 23 | 22 |
| Extraction | 23 | 23 | 19 | 19 |
| Scale | 1 | 1 | 1 | 1 |
| State | 0 | 0 | 0 | 0 |
| Refusal / format | 0 | 0 | 0 | 0 |
| Infrastructure | 0 | 0 | 0 | 1 |
| Harness | 0 | 0 | 0 | 0 |
| Unknown | 0 | 0 | 0 | 0 |
| **Total Failed Turns** | **59** | **52** | **43** | **43** |

All four versions use GPT-4.1 on the same golden set. v4 (few-shot examples) landed at the same accuracy as v3 — not an improvement on this model, which is why v3 stayed the final choice (see Prompt Evolution table above).

The automatic error labels provide a useful starting point for comparing prompt versions, but they do not always reflect the true root cause of a failure. Manual review of all **59 failed turns** in **v1** revealed three key observations:

- **Almost no genuine arithmetic errors:** The calculator tool consistently produced the correct result when given the correct inputs.
- **Most "calculation" errors were upstream reasoning errors:** These failures were typically caused by selecting the wrong table value, misinterpreting a negative sign, or choosing the wrong arithmetic operation before invoking the calculator.
- **Conversation state errors are not captured by the automatic taxonomy:** Errors in resolving follow-up references or maintaining conversational context usually appear under categories such as *calculation* or *extraction* and can only be identified through manual review.

The main failure patterns were:

| Root Cause | Observation | Addressed In |
| --- | --- | --- |
| **Conversation context** | Follow-up questions were sometimes linked to the previous operation instead of the previous value or metric. | v2 |
| **Negative values** | Parenthesised values were occasionally interpreted incorrectly. | v2, v3 |
| **Table extraction** | Similar row labels or adjacent year columns occasionally resulted in the wrong cell being selected. | Partially improved |
| **Operation selection** | Some comparison questions used the wrong arithmetic operation. | v2 |
| **Dataset noise** | A small number of incorrect or inconsistent ground-truth labels could not be corrected through prompting. | Not fixable |

---

### Findings

**v1** established the baseline and showed that most failures were not arithmetic problems. Instead, errors originated from incorrect value selection, conversation tracking, or table interpretation.

**v2** introduced targeted prompt rules to improve conversation handling and table grounding. These changes improved both turn and conversation accuracy, while also revealing a regression in how scaled values (e.g., "$15.5 billion") were interpreted.

**v3** addressed these regressions by introducing explicit rules for scaled values and improving extraction from financial tables. This produced the best overall performance without introducing new regressions.

**v4** added few-shot worked examples. On GPT-4.1 performance was unchanged — fixes and regressions cancelled out inside the dataset's contradictory sign conventions, at +17% input tokens. On the budget model (DeepSeek) it gained +2.1 points with no regressions: examples helped a smaller model follow conventions that rules alone did not, so v4 is kept as the budget-tier configuration while v3 remains the final prompt.

### Final Prompt Selection

Prompt **v3** achieved the highest performance, reaching **84.9% turn accuracy** and **75.0% conversation accuracy** on the frozen golden set.

Further prompt engineering was intentionally stopped at this point. Manual review showed that most remaining failures were caused by ambiguous table references or inconsistencies in the benchmark itself rather than prompt behaviour. Additional prompt rules were therefore unlikely to produce meaningful improvements without overfitting to dataset-specific quirks.

---

## Model Evaluation

The final **v3 prompt** was evaluated across five models using the same frozen **80-conversation golden set**. The evaluation covered frontier, mid-tier, and budget models across three providers to measure the accuracy-cost trade-off.

| Model | Turn Accuracy | Conversation Accuracy | Cost / Conversation |
| --- | ---: | ---: | ---: |
| claude-opus-4-8 | **87.7%** | **78.7%** | 11.3¢ |
| claude-sonnet-5 | 86.3% | 76.2% | 7.0¢ |
| gpt-4.1 | 84.9% | 75.0% | 2.5¢ |
| gpt-5.6-sol | 82.0% | 71.3% | 7.5¢ |
| deepseek-v4-flash | 81.0% | 68.8% | 0.2¢ |

Costs were calculated from actual token usage during evaluation runs using current list prices and assuming no prompt caching.

### Findings

- **The accuracy ceiling is measurable, not theoretical.**
  30 of 284 turns (≈10.6%) failed across all five models. These failures correspond to benchmark limitations identified during error analysis, including ambiguous references and inconsistent gold annotations — not model capability. This places the practical ceiling at approximately **89.4%**, with Opus 4.8 reaching **87.7%** — within 1.7 percentage points of the estimated maximum. Measured against only the answerable turns, Sonnet 5's effective accuracy is **96.5%**.

- **Task fitness matters more than model ranking.**
  The strongest general-purpose model did not produce the strongest benchmark result. gpt-5.6-sol performed below gpt-4.1 while generating significantly more tokens, showing that additional reasoning capability does not always translate into better task performance.

- **Different models solve different failure modes.**
  Compared with gpt-4.1, Opus 4.8 resolved 10 previously failing turns and Sonnet 5 resolved 6. This shows that some remaining failures were capability limitations rather than prompt limitations.

- **Real cost is driven by token usage, not list price alone.**
  Anthropic models processed approximately 3,500 tokens per request compared with ~2,000 for OpenAI models. Because the financial document is included in every conversation turn, token inflation significantly impacts total cost. This explains why Sonnet 5 and gpt-5.6-sol have similar per-conversation costs despite different list prices.

### Final Model Selection

**Claude Sonnet 5** was selected as the final model.

While Opus 4.8 achieved the highest accuracy, Sonnet 5 provides the better engineering trade-off:

- Only **1.4 percentage points lower accuracy** (4 additional failed turns).
- Approximately **38% lower cost per conversation**.
- Lower expected latency.

The remaining accuracy gap largely overlaps with the measured benchmark ceiling, meaning the additional cost of Opus provides diminishing returns.

Final model strategy:

- **Claude Sonnet 5:** production model.
- **Claude Opus 4.8:** accuracy ceiling reference.
- **DeepSeek-v4-flash:** low-cost model for future prompt iteration.

---

## Final Results

The frozen configuration — **Claude Sonnet 5 + prompt v3** — was evaluated **once** on the untouched dev split (421 conversations, 1,490 turns), which served as the held-out test set throughout development.

| Metric | Dev (final) | Golden (development) |
| --- | ---: | ---: |
| Turn accuracy | **82.5%** | 86.3% |
| Conversation accuracy | **73.6%** | 76.2% |

Three observations:

- **The golden-to-dev gap (~3.8 percentage points) is expected and honest.** The prompt was developed and selected on the frozen golden set, so those results naturally carry some selection bias. The development set remained untouched until the final evaluation, making its score the unbiased estimate of real-world performance. Without this protocol, the higher golden-set accuracy would have been reported instead.

- **Error propagation is largely eliminated.** Accuracy remains stable across later conversation turns (turn positions 0–6 range from 81–90%, with no downward trend as position increases), showing that the system maintains conversational context effectively. Most remaining conversation failures are isolated prediction errors rather than cascading failures caused by earlier mistakes.

- **Performance compares favourably with prior work.** The original ConvFinQA paper reports **68.9%** turn accuracy for the 2022 state-of-the-art model (FinQANet) and **89.4%** for human experts. The final system achieves **82.5%** on the development set using a single calculator tool and iterative prompt refinement, substantially outperforming the published baseline while approaching human-level performance.

> [!NOTE]
> Every number in this report — golden set and dev set alike — is backed by a committed artifact in `results/`, with the exact model, prompt version, and per-turn predictions used to produce it. See the README's "Understanding the results" section for how to read them.

## Future Work

- **Get the golden set checked by a human expert.** It was built by randomly sampling the train set, not by hand-checking each answer. This is why some "wrong" answers turned out to be gold-label errors, not model errors. A real deployment should have an expert review it.
- **Try a few more few-shot examples.** Prompt rules alone have run their course (see Final Prompt Selection above), but few-shot examples still helped the cheaper model. It's worth trying a couple more examples to see if they help the main model too.
- **Check if DeepSeek can replace Sonnet for cost savings.** With few-shot examples, DeepSeek reached 83.1%, close to Sonnet's 86.3% but not quite there. Worth testing further since it's far cheaper.
- **Revisit conversation history if conversations get much longer.** Right now the whole conversation is kept as-is (max 9 turns in this dataset), which works well. If real conversations get much longer, this may need to change.
- **Add a verifier step.** A cheap second check that confirms each answer's source cell before finalizing it — could catch the extraction mistakes that show up across every model tested, at roughly double the cost per turn.

**Production extensions (design already in place, per Design Decision 7):**

- **Prompt caching.** The document is sent again on every turn. Anthropic models use ~80% more tokens per request than OpenAI's for the same conversation (measured: ~3,500 vs ~2,000), so caching it would cut cost by a lot. Just a config change, no new code.
- **Session storage for multiple users.** Conversation history is already a simple list. Moving it to Redis/Postgres would let multiple users chat at once without touching the core logic.
- **A real database for results.** Swap the current JSON file storage for SQL once there are enough evaluation runs to make querying across them useful.
- **Retrieval, only if documents get too big.** Not needed now — documents are small enough to fit in the prompt. If that changes, the `ContextProvider` interface is already there to plug retrieval into.
- **Local model hosting.** For cases where financial data can't leave the company's own servers, swapping to a local model (vLLM/Ollama) is just a config change.
- **Guardrails for real deployment.** This prototype already has some — a safe calculator (no `eval`), a strict "answer only from the document" rule, and validated structured output. Missing for production: defense against prompt injection hidden inside an ingested document's text, and data-handling rules (redaction before logging/tracing, data residency) for real, non-public financials sent to a third-party model API.

## AI Tool Disclosure

Yes. I used coding assistants and generative AI tools throughout this assignment to improve development speed and support analysis. The overall solution design, implementation decisions, evaluation methodology, and final engineering choices remain my own.

| Area | How AI was Used |
| --- | --- |
| **Problem understanding** | To better understand the ConvFinQA task, existing approaches, and the challenges involved in multi-turn financial question answering. |
| **Data analysis** | To explore the dataset, understand its structure and distribution, identify potential noise, and validate observations made during manual analysis. |
| **Brainstorming** | To explore alternative solution designs, challenge assumptions, and evaluate different implementation approaches before making design decisions. |
| **Code development** | To accelerate implementation of supporting components such as evaluation scripts, golden-set generation, and utility functions. The overall architecture, implementation approach, and design decisions were my own. |
| **Debugging and testing** | To help identify bugs, validate logic, and improve test coverage during development. |
| **Report writing** | To proofread the report, improve grammar and sentence structure, and make the writing clearer and more concise. The technical content, analysis, and conclusions are my own. |

### Author's Note

>AI is a valuable engineering tool, particularly when working under tight time constraints and iterating rapidly. However, its value depends on how it is used. I believe it should support analysis, implementation, and experimentation—not replace engineering judgement.
>Throughout this project, I ensured I understood every part of the generated code, verified its correctness, and was able to modify it when required. AI accelerated development, but the solution, design decisions, evaluation process, and final implementation reflect my own understanding and engineering choices.
