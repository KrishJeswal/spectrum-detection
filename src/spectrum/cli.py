import os
from pathlib import Path
from typing import TYPE_CHECKING, Annotated

import typer

from spectrum.config import Config, ConfigError, load_config
from spectrum.data import download

if TYPE_CHECKING:
    import polars as pl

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


def _manifest(cfg: Config) -> "pl.DataFrame":
    from spectrum.data.manifest import read_manifest

    path = cfg.paths.processed / "manifest.parquet"
    if not path.exists():
        typer.echo(f"{path} not found; run `spectrum data build` first", err=True)
        raise typer.Exit(code=2)
    try:
        return read_manifest(path)
    except (ValueError, OSError) as e:
        typer.echo(f"cannot read {path}: {e}", err=True)
        raise typer.Exit(code=2) from None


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


@data_app.command("build")
def data_build(
    ctx: typer.Context,
    force: Annotated[
        bool,
        typer.Option("--force", help="Replace a manifest that differs (invalidates images/)."),
    ] = False,
    workers: Annotated[
        int, typer.Option("--workers", min=1, help="Processes for hashing. Default: CPU count.")
    ] = os.cpu_count() or 1,
) -> None:
    """Scan, dedup, group-split and subsample into manifest.parquet + balance report."""
    import json
    from dataclasses import asdict

    from spectrum.data.balance import format_report
    from spectrum.data.ingest import build_manifest
    from spectrum.data.manifest import file_sha256, id_hash, read_manifest, write_manifest
    from spectrum.fsutil import write_text_atomic

    cfg: Config = ctx.obj
    out = cfg.paths.processed
    path = out / "manifest.parquet"
    try:
        df, rows = build_manifest(cfg.paths.raw, cfg.data, workers=workers)
        if path.exists() and read_manifest(path).equals(df):
            status = "unchanged"
        elif path.exists() and not force:
            typer.echo(
                f"{path} exists and differs from this build; rerun with --force "
                "(degraded images and features built from the old manifest become invalid)",
                err=True,
            )
            raise typer.Exit(code=2)
        else:
            write_manifest(df, path)
            status = "written"

        report = format_report(rows)
        write_text_atomic(out / "balance_report.txt", report)
        meta = {
            "rows": df.height,
            "counts": {
                s: int(n) for s, n in df.group_by("split", maintain_order=True).len().rows()
            },
            "id_sha256": id_hash(df["image_id"]),
            "file_sha256": file_sha256(path),
            "data_config": asdict(cfg.data),
        }
        write_text_atomic(out / "manifest.meta.json", json.dumps(meta, indent=2) + "\n")
    except (ValueError, OSError) as e:
        typer.echo(f"data build failed: {e}", err=True)
        raise typer.Exit(code=2) from None
    typer.echo(report, nl=False)
    typer.echo(f"manifest {status}: {path} ({df.height} rows, sha256 {meta['file_sha256'][:12]})")


@data_app.command("degrade")
def data_degrade(
    ctx: typer.Context,
    cond: Annotated[
        list[str] | None,
        typer.Option("--cond", help="Condition id, e.g. r64_q75 (repeatable). Default: all."),
    ] = None,
    force: Annotated[
        bool, typer.Option("--force", help="Rebuild arrays made from a different manifest.")
    ] = False,
    workers: Annotated[
        int, typer.Option("--workers", min=1, help="Processes. Default: CPU count.")
    ] = os.cpu_count() or 1,
) -> None:
    """Degrade every manifest image to each condition into images/{cond}.npy."""
    from spectrum.data.degrade import DegradeError, degrade_all
    from spectrum.data.manifest import read_manifest

    cfg: Config = ctx.obj
    by_id = {c.id: c for c in cfg.conditions}
    unknown = [c for c in cond or [] if c not in by_id]
    if unknown:
        typer.echo(
            f"unknown condition(s): {', '.join(unknown)}; choose from {', '.join(by_id)}",
            err=True,
        )
        raise typer.Exit(code=2)
    path = cfg.paths.processed / "manifest.parquet"
    if not path.exists():
        typer.echo(f"{path} not found; run `spectrum data build` first", err=True)
        raise typer.Exit(code=2)
    chosen = [by_id[c] for c in dict.fromkeys(cond)] if cond else list(cfg.conditions)
    try:
        result = degrade_all(
            cfg.paths.raw,
            read_manifest(path),
            chosen,
            cfg.paths.processed / "images",
            workers=workers,
            force=force,
        )
    except (DegradeError, ValueError, OSError) as e:
        typer.echo(f"data degrade failed: {e}", err=True)
        raise typer.Exit(code=2) from None
    for cid, status in result.items():
        typer.echo(f"{cid}: {status}")


@features_app.command("validate")
def features_validate(
    ctx: typer.Context,
    branch: Annotated[str, typer.Argument(help="Feature branch: clip, imagenet or dct.")],
    cond: Annotated[
        list[str] | None,
        typer.Option("--cond", help="Condition id (repeatable). Default: all."),
    ] = None,
) -> None:
    """Check feature files against the manifest and the degraded images (exit 1 if invalid)."""
    from spectrum.features.store import BRANCH_DIMS, validate_features

    cfg: Config = ctx.obj
    by_id = {c.id: c for c in cfg.conditions}
    unknown = [c for c in cond or [] if c not in by_id]
    if branch not in BRANCH_DIMS or unknown:
        typer.echo(
            f"unknown branch or condition: {branch!r} {unknown}; branches {list(BRANCH_DIMS)}, "
            f"conditions {list(by_id)}",
            err=True,
        )
        raise typer.Exit(code=2)
    manifest = _manifest(cfg)
    failed = False
    for c in [by_id[c] for c in dict.fromkeys(cond)] if cond else cfg.conditions:
        problems = validate_features(
            cfg.paths.features, branch, c, manifest, cfg.paths.processed / "images"
        )
        failed |= bool(problems)
        typer.echo(f"{c.id}: {'; '.join(problems) if problems else 'ok'}")
    if failed:
        raise typer.Exit(code=1)


@features_app.command("vit")
def features_vit(
    ctx: typer.Context,
    model: Annotated[str, typer.Option("--model", help="clip or imagenet.")],
    cond: Annotated[
        list[str] | None,
        typer.Option("--cond", help="Condition id (repeatable). Default: all."),
    ] = None,
    device: Annotated[str, typer.Option("--device", help="auto, mps or cpu.")] = "auto",
    batch_size: Annotated[int, typer.Option("--batch-size", min=1)] = 64,
    force: Annotated[
        bool, typer.Option("--force", help="Re-extract features that fail validation.")
    ] = False,
) -> None:
    """Extract frozen ViT features for each condition (resumable; skips valid outputs)."""
    from spectrum.features import extract as extract_mod
    from spectrum.features.registry import VIT_MODELS
    from spectrum.features.store import FeatureError

    cfg: Config = ctx.obj
    by_id = {c.id: c for c in cfg.conditions}
    unknown = [c for c in cond or [] if c not in by_id]
    if model not in VIT_MODELS or unknown:
        typer.echo(
            f"unknown model or condition: {model!r} {unknown}; models {list(VIT_MODELS)}, "
            f"conditions {list(by_id)}",
            err=True,
        )
        raise typer.Exit(code=2)
    manifest = _manifest(cfg)
    try:
        from spectrum.features.vit import pick_device

        dev = pick_device(device)
        result = extract_mod.extract_vit(
            cfg.paths.features,
            cfg.paths.processed / "images",
            manifest,
            model,
            [by_id[c] for c in dict.fromkeys(cond)] if cond else list(cfg.conditions),
            dev,
            batch_size=batch_size,
            force=force,
            show_progress=True,
        )
    except (FeatureError, ValueError, OSError) as e:
        typer.echo(f"features vit failed: {e}", err=True)
        raise typer.Exit(code=2) from None
    for cid, status in result.items():
        typer.echo(f"{cid}: {status}")


@features_app.command("dct")
def features_dct(
    ctx: typer.Context,
    cond: Annotated[
        list[str] | None,
        typer.Option("--cond", help="Condition id (repeatable). Default: all."),
    ] = None,
    force: Annotated[
        bool, typer.Option("--force", help="Re-extract features that fail validation.")
    ] = False,
) -> None:
    """Extract 442-d multi-scale DCT features per condition on the CPU (resumable)."""
    from spectrum.features.extract import extract_dct
    from spectrum.features.store import FeatureError

    cfg: Config = ctx.obj
    by_id = {c.id: c for c in cfg.conditions}
    unknown = [c for c in cond or [] if c not in by_id]
    if unknown:
        typer.echo(f"unknown condition(s): {unknown}; choose from {list(by_id)}", err=True)
        raise typer.Exit(code=2)
    try:
        result = extract_dct(
            cfg.paths.features,
            cfg.paths.processed / "images",
            _manifest(cfg),
            [by_id[c] for c in dict.fromkeys(cond)] if cond else list(cfg.conditions),
            force=force,
            show_progress=True,
        )
    except (FeatureError, ValueError, OSError) as e:
        typer.echo(f"features dct failed: {e}", err=True)
        raise typer.Exit(code=2) from None
    for cid, status in result.items():
        typer.echo(f"{cid}: {status}")


@eval_app.command("run")
def eval_run(ctx: typer.Context) -> None:
    """Fit LR/MLP heads on every condition x feature set x seed; write results/metrics.parquet."""
    from spectrum.eval.run import EvalError, run_eval
    from spectrum.features.store import FeatureError

    cfg: Config = ctx.obj
    manifest = _manifest(cfg)
    try:
        df, run_dir = run_eval(cfg, manifest, log=typer.echo)
    except (EvalError, FeatureError, ValueError, OSError) as e:
        typer.echo(f"eval run failed: {e}", err=True)
        raise typer.Exit(code=2) from None
    typer.echo(f"{df.height} rows -> {cfg.paths.results / 'metrics.parquet'}; run folder {run_dir}")


@eval_app.command("controls")
def eval_controls(
    ctx: typer.Context,
    n_perm: Annotated[
        int, typer.Option("--n-perm", min=2, help="Label permutations per condition.")
    ] = 10,
) -> None:
    """Label-shuffle control (D-040) and lap_mean shortcut baseline -> results/controls*.parquet."""
    from spectrum.eval.controls import run_controls
    from spectrum.eval.run import EvalError
    from spectrum.features.store import FeatureError

    cfg: Config = ctx.obj
    manifest = _manifest(cfg)
    try:
        _, summary = run_controls(cfg, manifest, n_perm=n_perm, log=typer.echo)
    except (EvalError, FeatureError, ValueError, OSError) as e:
        typer.echo(f"eval controls failed: {e}", err=True)
        raise typer.Exit(code=2) from None
    for row in summary.iter_rows(named=True):
        typer.echo(
            f"{row['condition']}: mean shuffle AUC {row['mean_auc']:.4f} "
            f"[{row['lo']:.4f}, {row['hi']:.4f}] range {row['min_auc']:.4f}-{row['max_auc']:.4f} "
            + ("pass" if row["pass"] else "FAIL")
        )
    out = cfg.paths.results
    typer.echo(f"written {out / 'controls.parquet'}, {out / 'controls_summary.parquet'}")


@eval_app.command("deltas")
def eval_deltas(ctx: typer.Context) -> None:
    """Paired dAUC of dct+clip over each single branch -> results/deltas.parquet."""
    from spectrum.eval.deltas import run_deltas
    from spectrum.eval.run import EvalError
    from spectrum.features.store import FeatureError

    cfg: Config = ctx.obj
    manifest = _manifest(cfg)
    try:
        df = run_deltas(cfg, manifest, log=typer.echo)
    except (EvalError, FeatureError, ValueError, OSError) as e:
        typer.echo(f"eval deltas failed: {e}", err=True)
        raise typer.Exit(code=2) from None
    typer.echo(f"{df.height} rows -> {cfg.paths.results / 'deltas.parquet'}")


@report_app.command("plots")
def report_plots(ctx: typer.Context) -> None:
    """Every report figure: results figures from results/*.parquet, then the DCT figures."""
    from spectrum.features.store import FeatureError
    from spectrum.viz.dct import dct_figures
    from spectrum.viz.results import ResultsError, load_results, results_figures

    cfg: Config = ctx.obj
    out = cfg.paths.results / "figures"
    try:
        paths = results_figures(*load_results(cfg.paths.results), out, cfg.eval.n_bootstrap)
        paths += dct_figures(
            cfg.paths.features, cfg.paths.processed / "images", _manifest(cfg), cfg.conditions, out
        )
    except (ResultsError, FeatureError, ValueError, OSError) as e:
        typer.echo(f"report plots failed: {e}", err=True)
        raise typer.Exit(code=2) from None
    for path in paths:
        typer.echo(str(path))


@report_app.command("check")
def report_check(
    ctx: typer.Context,
    report: Annotated[Path, typer.Option("--report", help="Report to check.")] = Path("REPORT.md"),
) -> None:
    """Check that every number in REPORT.md sections 6-7 traces to results/."""
    from spectrum.report_check import ReportCheckError, check_report

    cfg: Config = ctx.obj
    try:
        text = report.read_text(encoding="utf-8")
        problems = check_report(text, cfg.paths.results, cfg.eval.n_bootstrap)
    except (ReportCheckError, OSError) as e:
        typer.echo(f"report check failed: {e}", err=True)
        raise typer.Exit(code=2) from None
    for problem in problems:
        typer.echo(problem)
    if problems:
        raise typer.Exit(code=1)
    typer.echo(f"{report}: every number in sections 6-7 traces to {cfg.paths.results}/")


@report_app.command("dct")
def report_dct(
    ctx: typer.Context,
    split: Annotated[str, typer.Option("--split", help="Manifest split to summarise.")] = "train",
) -> None:
    """Real-vs-fake DCT spectrum and coefficient heatmap figures per resolution."""
    from spectrum.features.store import FeatureError
    from spectrum.viz.dct import dct_figures

    cfg: Config = ctx.obj
    try:
        paths = dct_figures(
            cfg.paths.features,
            cfg.paths.processed / "images",
            _manifest(cfg),
            cfg.conditions,
            cfg.paths.results / "figures",
            split=split,
        )
    except (FeatureError, ValueError, OSError) as e:
        typer.echo(f"report dct failed: {e}", err=True)
        raise typer.Exit(code=2) from None
    for path in paths:
        typer.echo(str(path))


@demo_app.command("train-dct")
def demo_train_dct(ctx: typer.Context) -> None:
    """Fit the demo's preliminary DCT-only scorer (logistic regression per condition)."""
    import json

    from spectrum.features.store import FeatureError
    from spectrum.fsutil import write_text_atomic
    from spectrum.scorer import train_dct_scorers

    cfg: Config = ctx.obj
    out = cfg.paths.results / "demo" / "dct_scorer.json"
    try:
        model = train_dct_scorers(
            cfg.paths.features,
            cfg.paths.processed / "images",
            _manifest(cfg),
            cfg.conditions,
            seed=cfg.data.seed,
        )
        out.parent.mkdir(parents=True, exist_ok=True)
        write_text_atomic(out, json.dumps(model) + "\n")
    except (FeatureError, ValueError, OSError) as e:
        typer.echo(f"demo train-dct failed: {e}", err=True)
        raise typer.Exit(code=2) from None
    for cid, e in model["conditions"].items():
        xt = f", xtest AUC {e['xtest_auc']:.3f}" if "xtest_auc" in e else ""
        typer.echo(
            f"{cid}: C={e['C']:g}, val AUC {e['val_auc']:.3f}, test AUC {e['test_auc']:.3f}{xt}"
        )
    typer.echo(f"written {out}")


@demo_app.command("export")
def demo_export(ctx: typer.Context) -> None:
    """Export the demo's dct+clip logistic-regression classifiers (one per condition) as JSON."""
    import json

    from spectrum.eval.run import EvalError, grid_of
    from spectrum.features.store import FeatureError
    from spectrum.fsutil import write_text_atomic
    from spectrum.scorer import train_fusion_scorers

    cfg: Config = ctx.obj
    out = cfg.paths.results / "demo" / "fusion_scorer.json"
    try:
        model = train_fusion_scorers(
            cfg.paths.features,
            cfg.paths.processed / "images",
            _manifest(cfg),
            cfg.conditions,
            grid_of(cfg),
        )
        out.parent.mkdir(parents=True, exist_ok=True)
        write_text_atomic(out, json.dumps(model) + "\n")
    except (FeatureError, EvalError, ValueError, OSError) as e:
        typer.echo(f"demo export failed: {e}", err=True)
        raise typer.Exit(code=2) from None
    for cid, e in model["conditions"].items():
        typer.echo(
            f"{cid}: C={e['C']:g}, val AUC {e['val_auc']:.4f}, test AUC {e['test_auc']:.4f}, "
            f"xtest AUC {e['xtest_auc']:.4f}"
        )
    typer.echo(f"written {out}")


@demo_app.command("space")
def demo_space(
    out: Annotated[Path, typer.Option("--out", help="Space folder to write.")] = Path("dist/space"),
) -> None:
    """Assemble a self-contained Hugging Face Space (app, package, classifiers, requirements)."""
    from spectrum.space import SpaceError, assemble_space

    root = Path(__file__).resolve().parents[2]
    try:
        files = assemble_space(root, out)
    except (SpaceError, OSError) as e:
        typer.echo(f"demo space failed: {e}", err=True)
        raise typer.Exit(code=2) from None
    typer.echo(f"wrote {len(files)} files to {out}; push that folder to the Space repo")


@demo_app.command("run")
def demo_run(
    ctx: typer.Context,
    port: Annotated[int, typer.Option("--port", help="Local port.")] = 7860,
    share: Annotated[bool, typer.Option("--share", help="Create a public Gradio link.")] = False,
) -> None:
    """Launch the Gradio demo locally."""
    cfg: Config = ctx.obj
    try:
        import gradio  # noqa: F401
    except ImportError:
        typer.echo("the demo needs Gradio: run `uv sync --group demo` first", err=True)
        raise typer.Exit(code=2) from None
    from spectrum import demo

    try:
        app_ = demo.build_app(cfg.paths.results / "figures")
    except (FileNotFoundError, ValueError) as e:
        typer.echo(f"demo run failed: {e}", err=True)
        raise typer.Exit(code=2) from None
    demo.launch(app_, server_port=port, share=share)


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
