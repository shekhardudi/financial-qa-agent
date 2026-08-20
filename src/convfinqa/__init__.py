"""ConvFinQA — conversational numerical QA over financial documents.

- ``models``        dataset and structured-output schemas
- ``data``          loading/validation and document serialization
- ``prompts``       versioned system-prompt templates (immutable files)
- ``agent``         PydanticAI agent, calculator tool, context seam
- ``conversation``  multi-turn state handling
- ``observability`` logging, optional tracing, per-turn traces
- ``evaluation``    golden dataset, matcher, metrics, runner, result store
- ``config``        settings from environment / .env
- ``resilience``    backoff/retry for transient provider failures
"""
