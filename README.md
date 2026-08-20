# ConvFinQA — Conversational QA over Financial Documents

An LLM prototype that answers multi-turn numerical questions about financial
reports ("What was net cash in 2009?" → "And 2008?" → "What's the percentage
change?"). The model reads the full document, keeps the whole conversation in
context, delegates arithmetic to an exact calculator tool, and returns every
answer as a validated structured object. Built on [PydanticAI](https://ai.pydantic.dev),
provider-agnostic (Anthropic, OpenAI, DeepSeek, or any local vLLM/Ollama endpoint).

Findings, evaluation results, and design decisions are in [REPORT.md](REPORT.md)

## Install

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
cp .env.example .env     # then put your ANTHROPIC_API_KEY (or OPENAI_API_KEY) in .env
```

Pick a model in `.env`, e.g. `MODEL=anthropic:claude-sonnet-5`.

## Try it

Chat with a document (multi-turn — follow-ups like "and the year before?" work):

```bash
uv run main chat "Single_JKHY/2009/page_28.pdf-3"
```

To try a different document, pick any other record id from the dataset:

```bash
python3 -c "import json; d=json.load(open('data/convfinqa_dataset.json')); print(d['dev'][0]['id'])"
```

## Evaluate

**1. The golden set ships with the repo** — the frozen benchmark for comparing
prompts/models is committed at `data/golden/golden_train_golden_v1.json`
(80 conversations / 284 turns, stratified from the train split, checksummed).
Don't rebuild it; to freeze a *new* version for future work:

```bash
uv run python scripts/build_golden.py --n 80 --version <new_tag>
```

**2. Run an evaluation** (writes a JSON artifact to `results/`):

```bash
uv run main eval                 # golden set (default)
uv run main eval --full          # entire dev split — final numbers
```

**3. Compare prompts or models** — override via env vars, one artifact per run:

```bash
PROMPT_VERSION=v3 uv run main eval
MODEL=anthropic:claude-sonnet-5 uv run main eval
```

Prompt versions are immutable files in `src/convfinqa/prompts/system/`
(`v1.md`–`v4.md`; **v3 is the frozen default**, v4 adds few-shot exemplars);
add a new file to try a new prompt — never edit an old one.

**4. Analyze results:**

```bash
uv run python scripts/analyze_results.py                          # latest run
uv run python scripts/analyze_results.py results/a.json results/b.json   # compare runs
```

Artifacts record accuracy (overall, per turn position, lookup vs computed),
failure categories, and every failed turn with the model's reasoning.
If a run loses turns to rate limits or quota, re-run just those conversations
and patch the artifact in place:

```bash
uv run python scripts/rerun_infra.py results/<artifact>.json
```

## Understanding the results

Every `eval` run writes one self-contained JSON file to `results/`, named
`<timestamp>_<model>_<prompt-version>_<scope>.json`. The repo ships with the
real artifacts behind [REPORT.md](REPORT.md) already committed — e.g.
`results/20260721T021841Z_anthropic_claude-sonnet-5_v3_dev.json` is the final
dev-set run — so you can inspect actual results without running anything.

Each file has four parts:

```
config      the exact settings that produced this run (model, prompt version,
            tolerances, seed) — so any two artifacts are directly comparable
metadata    what was evaluated (golden set version, or split + sample size)
aggregates  the headline numbers (see below)
turns       one row per question: the question, gold answer, model's
            prediction, whether it matched, and the model's reasoning
```

Inside `aggregates`:

| Field | Meaning |
| --- | --- |
| `turn_accuracy` | % of individual questions answered correctly |
| `turn_accuracy_excluding_infra` | same, minus turns lost to rate limits/quota (not model error) |
| `conversation_accuracy` | % of *entire conversations* with every turn correct (stricter — one miss fails the whole conversation) |
| `accuracy_by_turn_position` | accuracy at turn 0, 1, 2... — reveals whether errors compound as a conversation goes on |
| `lookup_accuracy` / `compute_accuracy` | accuracy on simple lookups vs. questions needing a calculation |
| `error_categories` | failed turns grouped by cause (extraction, calculation, scale, state, infra, ...) |
| `scale_adjusted_matches` | answers accepted despite differing by ×100/÷100 (e.g. 0.14 vs 14%) |

You rarely need to read the raw JSON — `scripts/analyze_results.py` prints all
of the above as readable text, plus every failed turn with the model's own
reasoning attached:

```bash
uv run python scripts/analyze_results.py results/20260721T021841Z_anthropic_claude-sonnet-5_v3_dev.json
```

## Tests

No API key needed (agents run against PydanticAI test models):

```bash
uv run pytest
```

## Layout

```
src/convfinqa/        the package: agent, prompts, conversation state, evaluation
src/main.py           CLI (chat, eval)
scripts/              one-off utilities (build golden set, analyze, rerun infra failures)
data/golden/          frozen evaluation sets (committed)
results/              evaluation artifacts (generated)
REPORT.md             findings and evaluation results
```
