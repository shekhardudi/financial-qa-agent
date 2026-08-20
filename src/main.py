"""
ConvFinQA CLI

  chat <record_id>   Interactive QA over one document (multi-turn state kept)
  eval               Score the system: golden set (default), split sample, or full split

Configuration comes from the environment / .env (see .env.example).
One-off utilities (building golden sets, analyzing results) live in scripts/.
"""

import typer
from rich import print as rich_print

app = typer.Typer(
    name="main",
    help="ConvFinQA: conversational numerical QA over financial documents",
    add_completion=True,
    no_args_is_help=True,
)


@app.command()
def chat(
    record_id: str = typer.Argument(..., help="ID of the record to chat about"),
    verbose: bool = typer.Option(False, "--verbose", help="Also print the model's reasoning"),
) -> None:
    """Ask questions about a specific record"""
    import asyncio

    from src.convfinqa.config import get_settings
    from src.convfinqa.conversation.runner import ConversationRunner
    from src.convfinqa.data.loader import load_record
    from src.convfinqa.observability import configure_logging, configure_tracing
    from src.convfinqa.resilience import EXPECTED_FAILURES

    settings = get_settings()
    configure_logging(settings)
    configure_tracing(settings)

    try:
        record = load_record(record_id, settings.dataset_path)
    except KeyError as exc:
        rich_print(f"[red]{exc.args[0]}[/red]")
        raise typer.Exit(1) from exc
    
    runner = ConversationRunner(record.doc, record.id, settings)
    rich_print(
        f"[dim]Loaded {record.id}| "
        f"model={settings.model} prompt={settings.prompt_version}. Type 'exit' to quit.[/dim]"
    )

    while True:
        message = input(">>> ")
        if message.strip().lower() in {"exit", "quit"}:
            break
        
        try:
            answer = asyncio.run(runner.ask(message))
        except EXPECTED_FAILURES as exc:
            # Provider/limit failures: surface and keep the REPL alive.
            # Anything else is a bug — let it crash with a traceback.
            rich_print(f"[red]{type(exc).__name__}: {exc}[/red]")
            continue

        rich_print(
            f"[blue][bold]assistant:[/bold] {answer.value}"
            f"{f' ({answer.unit})' if answer.unit else ''}[/blue]"
        )
        if verbose:
            rich_print(f"[dim]{answer.reasoning}[/dim]")


@app.command()
def eval(
    golden: bool = typer.Option(True, "--golden/--split", help="Frozen golden set (default) or a split sample"),
    split: str = typer.Option("dev", help="Dataset split (with --split)"),
    sample: int = typer.Option(50, help="Stratified sample size (with --split)"),
    full: bool = typer.Option(False, "--full", help="Whole split — final reported numbers only"),
) -> None:
    """Run the evaluation harness and write a results artifact"""
    from src.convfinqa.config import get_settings
    from src.convfinqa.evaluation.runner import run_eval
    from src.convfinqa.observability import configure_logging, configure_tracing

    settings = get_settings()
    configure_logging(settings)
    configure_tracing(settings)
    artifact = run_eval(
        settings,
        split=split,
        sample_size=None if full else sample,
        use_golden=golden and not full,
    )
    rich_print(f"[green]results written to {artifact}[/green]")


if __name__ == "__main__":
    app()
