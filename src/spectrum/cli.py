from pathlib import Path
from typing import Annotated

import typer

from spectrum.config import Config, ConfigError, load_config
from spectrum.data import download

app = typer.Typer(no_args_is_help=True, add_completion=False)


def _group(name: str, help_text: str) -> typer.Typer:
    group = typer.Typer(invoke_without_command=True)

    @group.callback()
    def _show_help(ctx: typer.Context) -> None:
        if ctx.invoked_subcommand is None:
            typer.echo(ctx.get_help())

    app.add_typer(group, name=name, help=help_text)
    return group


data_app = _group("data", "Download, build the manifest, degrade to the 12 conditions.")
features_app = _group("features", "Extract and validate ViT / DCT feature files.")
eval_app = _group("eval", "Train heads and evaluate across conditions.")
report_app = _group("report", "Regenerate report figures from results/.")
demo_app = _group("demo", "Run the Gradio demo.")


@data_app.command("download")
def data_download(
    ctx: typer.Context,
    dataset: Annotated[
        list[str] | None,
        typer.Option("--dataset", "-d", help="Dataset to fetch (repeatable). Default: all."),
    ] = None,
    force: Annotated[
        bool, typer.Option("--force", help="Re-download even if the dataset is present.")
    ] = False,
) -> None:
    """Fetch the Kaggle datasets into paths.raw; complete copies are skipped."""
    cfg: Config = ctx.obj
    names = dataset or list(download.DATASETS)
    unknown = [n for n in names if n not in download.DATASETS]
    if unknown:
        typer.echo(
            f"unknown dataset(s): {', '.join(unknown)}; choose from {', '.join(download.DATASETS)}",
            err=True,
        )
        raise typer.Exit(code=2)
    for name in names:
        try:
            status = download.download_dataset(
                cfg.paths.raw, download.DATASETS[name], download.kaggle_fetch, force=force
            )
        except (download.DownloadError, OSError) as e:
            typer.echo(f"{name}: {e}", err=True)
            raise typer.Exit(code=2) from None
        typer.echo(f"{name}: {status}")


@app.callback()
def main(
    ctx: typer.Context,
    config: Annotated[Path, typer.Option("--config", "-c", help="Path to the YAML config.")] = Path(
        "configs/default.yaml"
    ),
) -> None:
    """Low-resolution deepfake face detection: multi-scale DCT + frozen ViT."""
    try:
        ctx.obj = load_config(config)
    except FileNotFoundError:
        typer.echo(f"config file not found: {config}", err=True)
        raise typer.Exit(code=2) from None
    except OSError as e:
        typer.echo(f"cannot read config {config}: {e.strerror or e}", err=True)
        raise typer.Exit(code=2) from None
    except ConfigError as e:
        typer.echo(f"invalid config {config}: {e}", err=True)
        raise typer.Exit(code=2) from None
