import re
from pathlib import Path
from typing import Any

import polars as pl

from spectrum.viz.results import claims_table, summarise_metrics
from spectrum.viz.style import MINUS

# Numbers that are protocol constants or derived arithmetic, not measurements.
CONSTANTS = {
    "0.05": "significance level",
    "0.40": "label-shuffle leak bound (D-040)",
    "0.60": "label-shuffle leak bound (D-040)",
    "0.002": "2/1001, the smallest two-sided bootstrap p with 1,000 resamples",
    "0.00104": "0.05/48, Holm's first threshold over 48 claims",
}
# Exploratory figures the report labels as such ("not stored in results/").
EXPLORATORY = {
    "0.492": "mean of 60 extra label-shuffle permutations at r128_q50",
    "0.504": "mean shuffled-val AUC of those permutations",
}
NUMBER = re.compile(rf"(?<![\w.])[{MINUS}-]?\d+\.\d{{2,}}(?![\d])")
AUC_HEADER = "| condition | dct | imagenet | clip | dct+clip |"
PRELIM_HEADER = "| | none | q90 | q75 | q50 |"
CLAIMS_HEADER = "| head | eval set | fusion better | no claim | fusion worse |"


class ReportCheckError(Exception):
    pass


def load_sources(results_dir: Path) -> dict[str, pl.DataFrame]:
    out = {}
    for name in ("metrics", "deltas", "controls", "controls_summary"):
        path = results_dir / f"{name}.parquet"
        if not path.exists():
            raise ReportCheckError(f"{path} not found; run the eval commands first")
        out[name] = pl.read_parquet(path)
    return out


def _section(text: str, start: str, end: str) -> str:
    a = text.find(f"\n## {start}")
    b = text.find(f"\n## {end}", a + 1)
    if a == -1:
        raise ReportCheckError(f"report has no section {start}")
    return text[a : b if b != -1 else None]


def _floats(df: pl.DataFrame) -> list[float]:
    cols = [c for c, t in df.schema.items() if t.is_float()]
    return [v for c in cols for v in df[c].drop_nulls().drop_nans().to_list()]


def _pool(sources: dict[str, pl.DataFrame], n_boot: int) -> list[float]:
    metrics = sources["metrics"]
    summary = summarise_metrics(metrics)
    rates = metrics.group_by("condition", "feature_set", "head", "eval_set").agg(
        pl.col(c).mean() for c in ("tpr", "tnr") if c in metrics.columns
    )
    return [
        *_floats(summary),
        *_floats(rates),
        *_floats(sources["deltas"].select("delta", "lo", "hi")),
        *_floats(claims_table(sources["deltas"], n_boot)),
        *_floats(sources["controls"]),
        *_floats(sources["controls_summary"]),
    ]


def _number(s: str) -> float:
    return float(s.replace(MINUS, "-"))


def _fmt(v: float, decimals: int) -> str:
    return f"{v:.{decimals}f}"


def _auc(summary: pl.DataFrame, cond: str, fs: str, head: str, es: str) -> float | None:
    rows = summary.filter(
        (pl.col("condition") == cond)
        & (pl.col("feature_set") == fs)
        & (pl.col("head") == head)
        & (pl.col("eval_set") == es)
    )
    return rows["auc"][0] if rows.height else None


def _cells(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


RATES_HEADER = (
    "| feature set | head | test TPR (fakes) | test TNR (reals) "
    "| xtest TPR (fakes) | xtest TNR (reals) |"
)
SHUFFLE_HEADER = "| condition | mean AUC | Bonferroni interval | min–max of 10 fits | pass |"  # noqa: RUF001
LAP_MEAN = re.compile(
    rf"`lap_mean` alone scores test AUC ([{MINUS}\d.]+) \[([\d.]+), ([\d.]+)\] "
    rf"and xtest ([{MINUS}\d.]+) \[([\d.]+), ([\d.]+)\]"
)
DASH = "–"  # noqa: RUF001


def _one(df: pl.DataFrame, **keys: str) -> dict[str, Any] | None:
    rows = df.filter(*(pl.col(k) == v for k, v in keys.items()))
    return rows.row(0, named=True) if rows.height == 1 else None


def _auc_row(cells: list[str], ctx: dict[str, Any]) -> list[tuple[str, str, str | None]]:
    if ctx["eval_set"] is None:
        raise ValueError("AUC table without a preceding **Test AUC** / **xtest AUC** label")
    out = []
    cond = cells[0]
    for fs, cell in zip(("dct", "imagenet", "clip", "dct+clip"), cells[1:], strict=True):
        for head, shown in zip(("lr", "mlp"), cell.split(" / "), strict=True):
            row = _one(
                ctx["summary"], condition=cond, feature_set=fs, head=head, eval_set=ctx["eval_set"]
            )
            out.append(
                (
                    f"{ctx['eval_set']} AUC {cond} {fs} {head}",
                    shown,
                    None if row is None else _fmt(row["auc"], 3),
                )
            )
    return out


def _prelim_row(cells: list[str], ctx: dict[str, Any]) -> list[tuple[str, str, str | None]]:
    out = []
    res = cells[0].split()[0]
    for q, cell in zip(("none", "90", "75", "50"), cells[1:], strict=True):
        cond = f"{res}_q{q}"
        for es, shown in zip(("test", "xtest"), cell.split(" / "), strict=True):
            row = _one(ctx["summary"], condition=cond, feature_set="dct", head="lr", eval_set=es)
            out.append(
                (f"preliminary {cond} {es}", shown, None if row is None else _fmt(row["auc"], 3))
            )
    return out


def _claims_row(cells: list[str], ctx: dict[str, Any]) -> list[tuple[str, str, str | None]]:
    head, es = cells[0].lower(), cells[1]
    part = ctx["claims"].filter((pl.col("head") == head) & (pl.col("eval_set") == es))
    names = ("fusion better", "no claim", "fusion worse")
    if len(cells) != 5:
        raise ValueError("expected 5 cells")
    return [
        (f"claims {cells[0]} {es} {c}", shown, str(part.filter(pl.col("claim") == c).height))
        for c, shown in zip(names, cells[2:5], strict=True)
    ]


def _rates_row(cells: list[str], ctx: dict[str, Any]) -> list[tuple[str, str, str | None]]:
    fs, head = cells[0], cells[1]
    out = []
    cols = (("test", "tpr"), ("test", "tnr"), ("xtest", "tpr"), ("xtest", "tnr"))
    for (es, rate), shown in zip(cols, cells[2:], strict=True):
        v = ctx["rates"].filter(
            (pl.col("feature_set") == fs) & (pl.col("head") == head) & (pl.col("eval_set") == es)
        )[rate]
        want = None if v.is_empty() else f"{_fmt(v.min(), 3)}{DASH}{_fmt(v.max(), 3)}"
        out.append((f"class rates {fs} {head} {es} {rate}", shown, want))
    return out


def _shuffle_row(cells: list[str], ctx: dict[str, Any]) -> list[tuple[str, str, str | None]]:
    cond = cells[0]
    row = _one(ctx["controls_summary"], condition=cond)
    if row is None:
        return [(f"label shuffle {cond}", cells[1], None)]
    passed = cells[4].strip("*")
    return [
        (f"label shuffle {cond} mean", cells[1], _fmt(row["mean_auc"], 4)),
        (
            f"label shuffle {cond} interval",
            cells[2],
            f"[{_fmt(row['lo'], 4)}, {_fmt(row['hi'], 4)}]",
        ),
        (
            f"label shuffle {cond} min-max",
            cells[3],
            f"{_fmt(row['min_auc'], 4)}{DASH}{_fmt(row['max_auc'], 4)}",
        ),
        (f"label shuffle {cond} pass", passed, "yes" if row["pass"] else "no"),
    ]


TABLES = {
    AUC_HEADER: _auc_row,
    PRELIM_HEADER: _prelim_row,
    CLAIMS_HEADER: _claims_row,
    RATES_HEADER: _rates_row,
    SHUFFLE_HEADER: _shuffle_row,
}


def _check_lap_mean(section: str, controls: pl.DataFrame) -> list[str]:
    match = LAP_MEAN.search(section)
    if match is None:
        return []
    problems = []
    shown = [g.replace(MINUS, "-") for g in match.groups()]
    for es, (auc, lo, hi) in (("test", shown[:3]), ("xtest", shown[3:])):
        row = _one(controls, kind="shortcut_lap_mean", eval_set=es)
        want = None if row is None else [_fmt(row[k], 3) for k in ("auc", "auc_lo", "auc_hi")]
        if want != [auc, lo, hi]:
            problems.append(f"lap_mean {es}: shows {[auc, lo, hi]}, results give {want}")
    return problems


def _check_tables(section: str, sources: dict[str, pl.DataFrame], n_boot: int) -> list[str]:
    metrics = sources["metrics"]
    ctx: dict[str, Any] = {
        "summary": summarise_metrics(metrics),
        "claims": claims_table(sources["deltas"], n_boot),
        "controls_summary": sources["controls_summary"],
        "rates": metrics.group_by("condition", "feature_set", "head", "eval_set").agg(
            pl.col(c).mean() for c in ("tpr", "tnr") if c in metrics.columns
        ),
        "eval_set": None,
    }
    problems: list[str] = _check_lap_mean(section, sources["controls"])
    lines = section.splitlines()
    for i, line in enumerate(lines):
        low = line.lower()
        if "**test auc**" in low:
            ctx["eval_set"] = "test"
        elif "**xtest auc**" in low:
            ctx["eval_set"] = "xtest"
        checker = TABLES.get(line.strip())
        if checker is None:
            continue
        for row in lines[i + 2 :]:
            if not row.strip().startswith("|"):
                break
            try:
                cells = checker(_cells(row), ctx)
            except (ValueError, IndexError, TypeError) as e:
                problems.append(f"malformed table row ({e}): {row.strip()}")
                continue
            problems.extend(
                f"{label}: shows {shown}, results give {'nothing' if want is None else want}"
                for label, shown, want in cells
                if shown != want
            )
    return problems


def check_report(text: str, results_dir: Path, n_boot: int = 1000) -> list[str]:
    """Problems with sections 6-7 of the report: table cells that differ from the results, and
    decimals that match no value in results/ at the precision shown. Tables (AUC, preliminary,
    claims, class rates, label shuffle) and the lap_mean line are recomputed exactly; other prose
    decimals only pass a membership test against the pooled results."""
    sources = load_sources(results_dir)
    section = _section(text, "6.", "8.")
    problems = _check_tables(section, sources, n_boot)
    pool = _pool(sources, n_boot)
    by_decimals: dict[int, set[str]] = {}
    for match in NUMBER.finditer(section):
        shown = match.group().replace(MINUS, "-")
        if shown.lstrip("-") in CONSTANTS or shown in EXPLORATORY:
            continue
        decimals = len(shown.split(".")[1])
        if decimals not in by_decimals:
            by_decimals[decimals] = {_fmt(v, decimals) for v in pool}
        if _fmt(_number(shown), decimals) not in by_decimals[decimals]:
            line = section[: match.start()].count("\n") + 1
            problems.append(f"{shown} (section 6-7, line {line}) matches no value in results/")
    return problems
