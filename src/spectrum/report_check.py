import re
from pathlib import Path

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


def _check_tables(section: str, sources: dict[str, pl.DataFrame], n_boot: int) -> list[str]:
    summary = summarise_metrics(sources["metrics"])
    claims = claims_table(sources["deltas"], n_boot)
    problems: list[str] = []
    lines = section.splitlines()
    eval_set = None
    for i, line in enumerate(lines):
        low = line.lower()
        if "**test auc**" in low:
            eval_set = "test"
        elif "**xtest auc**" in low:
            eval_set = "xtest"
        header = line.strip()
        if header not in (AUC_HEADER, PRELIM_HEADER, CLAIMS_HEADER):
            continue
        for row in lines[i + 2 :]:
            if not row.strip().startswith("|"):
                break
            cells = _cells(row)
            if header == AUC_HEADER:
                if eval_set is None:
                    problems.append(f"AUC table without a Test/xtest AUC label: {row.strip()}")
                    continue
                cond = cells[0]
                for fs, cell in zip(
                    ("dct", "imagenet", "clip", "dct+clip"), cells[1:], strict=True
                ):
                    for head, shown in zip(("lr", "mlp"), cell.split(" / "), strict=True):
                        want = _auc(summary, cond, fs, head, eval_set)
                        if want is None or _fmt(want, 3) != shown:
                            problems.append(
                                f"{eval_set} AUC table {cond} {fs} {head}: shows {shown}, "
                                f"results give {'nothing' if want is None else _fmt(want, 3)}"
                            )
            elif header == PRELIM_HEADER:
                res = cells[0].split()[0]
                for q, cell in zip(("none", "90", "75", "50"), cells[1:], strict=True):
                    cond = f"{res}_q{q}"
                    for es, shown in zip(("test", "xtest"), cell.split(" / "), strict=True):
                        want = _auc(summary, cond, "dct", "lr", es)
                        if want is None or _fmt(want, 3) != shown:
                            problems.append(f"preliminary table {cond} {es}: shows {shown}")
            else:
                head, es = cells[0].lower(), cells[1]
                part = claims.filter((pl.col("head") == head) & (pl.col("eval_set") == es))
                want = [
                    part.filter(pl.col("claim") == c).height
                    for c in ("fusion better", "no claim", "fusion worse")
                ]
                if [int(c) for c in cells[2:5]] != want:
                    problems.append(
                        f"claims table {cells[0]} {es}: shows {cells[2:5]}, want {want}"
                    )
    return problems


def check_report(text: str, results_dir: Path, n_boot: int = 1000) -> list[str]:
    """Problems with sections 6-7 of the report: table cells that differ from the results, and
    decimals that match no value in results/ at the precision shown."""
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
