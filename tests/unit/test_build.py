import hashlib
import json
from pathlib import Path

import polars as pl
import pytest
from PIL import Image
from typer.testing import CliRunner

from spectrum.cli import app
from spectrum.config import load_config
from spectrum.data.ingest import build_manifest, image_id
from spectrum.data.manifest import (
    SCHEMA,
    SPLIT_ORDER,
    id_hash,
    read_manifest,
    write_manifest,
)

runner = CliRunner()


@pytest.fixture
def build(make_config):
    def run(raw: Path, workers: int = 1, **over: object):
        cfg = load_config(make_config(raw, **over))
        return build_manifest(cfg.paths.raw, cfg.data, workers=workers)

    return run


def test_counts_labels_and_sources(build, raw_tree):
    df, _ = build(raw_tree)
    counts = df.group_by("split", "label").len().sort("split", "label").rows()
    assert sorted(counts) == sorted(
        (s, y, 2) for s in ("train", "val", "test", "xtest") for y in (0, 1)
    )
    assert set(df.filter(pl.col("split") == "xtest")["source"]) == {"x140k"}
    assert set(df.filter(pl.col("split") != "xtest")["source"]) == {"primary"}


def test_schema_and_row_order(build, raw_tree):
    df, _ = build(raw_tree)
    assert dict(df.schema) == SCHEMA
    keys = [(SPLIT_ORDER.index(s), p) for s, p in zip(df["split"], df["orig_path"], strict=True)]
    assert keys == sorted(keys)


def test_ids_unique_and_formatted(build, raw_tree):
    df, _ = build(raw_tree)
    assert df["image_id"].n_unique() == df.height
    for iid, src in zip(df["image_id"], df["source"], strict=True):
        assert iid.startswith("mk_" if src == "primary" else "x140_")


def test_image_id_strips_redundant_class_prefix():
    assert image_id("primary", "manjilkarki/Dataset/Train/Real/real_12.jpg", 0) == "mk_real_12"
    assert image_id("primary", "manjilkarki/Dataset/Train/Fake/fake_0.jpg", 1) == "mk_fake_0"
    assert image_id("x140k", "xhlulu140k/x/test/fake/00276TOPP4.jpg", 1) == "x140_fake_00276TOPP4"


def test_no_md5_or_group_shared_between_splits(build, raw_tree):
    df, _ = build(raw_tree)
    assert df["md5"].n_unique() == df.height
    per_group = df.group_by("group_id").agg(pl.col("split").n_unique())
    assert per_group["split"].max() == 1


def test_exact_duplicate_never_appears_twice(build, raw_tree):
    df, _ = build(raw_tree)
    paths = set(df["orig_path"])
    assert (
        not {
            "manjilkarki/Dataset/Train/Real/real_0.jpg",
            "manjilkarki/Dataset/Train/Real/real_dup.jpg",
        }
        <= paths
    )


def test_wrong_source_size_names_the_file(build, raw_tree):
    bad = raw_tree / "manjilkarki/Dataset/Train/Fake/fake_7.jpg"
    Image.new("RGB", (31, 32)).save(bad)
    with pytest.raises(ValueError, match=r"fake_7\.jpg.*31x32.*32x32"):
        build(raw_tree)


def test_workers_do_not_change_the_result(build, raw_tree):
    one, _ = build(raw_tree, workers=1)
    two, _ = build(raw_tree, workers=2)
    assert one.equals(two)


def test_rebuild_writes_byte_identical_file(build, tmp_path, raw_tree):
    a = tmp_path / "a/manifest.parquet"
    b = tmp_path / "b/manifest.parquet"
    write_manifest(build(raw_tree)[0], a)
    write_manifest(build(raw_tree)[0], b)
    assert a.read_bytes() == b.read_bytes()


def test_balance_rows_cover_every_split(build, raw_tree):
    _, rows = build(raw_tree)
    assert [r["split"] for r in rows] == list(SPLIT_ORDER)
    assert rows[-1]["ac3_pass"] is None


def test_manifest_roundtrip_and_validation(build, tmp_path, raw_tree):
    df, _ = build(raw_tree)
    path = tmp_path / "m.parquet"
    write_manifest(df, path)
    assert read_manifest(path).equals(df)
    with pytest.raises(ValueError, match="label"):
        write_manifest(df.with_columns(pl.col("label").cast(pl.Int64)), tmp_path / "x.parquet")
    with pytest.raises(ValueError, match="columns"):
        write_manifest(df.drop("phash"), tmp_path / "y.parquet")


def test_id_hash_contract():
    expected = hashlib.sha256(b"a\nb\nc").hexdigest()
    assert id_hash(["a", "b", "c"]) == expected


def cli(cfg: Path, *args: str):
    return runner.invoke(app, ["-c", str(cfg), "data", "build", "--workers", "1", *args])


def test_cli_build_writes_outputs_and_is_idempotent(tmp_path, raw_tree, make_config):
    cfg = make_config(raw_tree)
    first = cli(cfg)
    assert first.exit_code == 0, first.output
    out = tmp_path / "processed"
    manifest = out / "manifest.parquet"
    assert "written" in first.output
    assert "AC3" in (out / "balance_report.txt").read_text(encoding="utf-8")
    meta = json.loads((out / "manifest.meta.json").read_text(encoding="utf-8"))
    df = read_manifest(manifest)
    assert meta["id_sha256"] == id_hash(df["image_id"])
    assert meta["counts"] == {"train": 4, "val": 4, "test": 4, "xtest": 4}
    before = manifest.stat().st_mtime_ns
    second = cli(cfg)
    assert second.exit_code == 0
    assert "unchanged" in second.output
    assert manifest.stat().st_mtime_ns == before


def test_cli_refuses_to_replace_a_different_manifest_without_force(tmp_path, raw_tree, make_config):
    cli(make_config(raw_tree))
    old = (tmp_path / "processed/manifest.parquet").read_bytes()
    cfg2 = make_config(raw_tree, seed=1)
    refused = cli(cfg2)
    assert refused.exit_code == 2
    assert "--force" in refused.output
    assert (tmp_path / "processed/manifest.parquet").read_bytes() == old
    forced = cli(cfg2, "--force")
    assert forced.exit_code == 0, forced.output
    assert (tmp_path / "processed/manifest.parquet").read_bytes() != old


def test_cli_bad_source_exits_2(raw_tree, make_config):
    Image.new("RGB", (8, 8)).save(raw_tree / "manjilkarki/Dataset/Train/Real/real_3.jpg")
    result = cli(make_config(raw_tree))
    assert result.exit_code == 2
    assert "real_3.jpg" in result.output


def test_cli_missing_raw_exits_2(tmp_path, make_config):
    result = cli(make_config(tmp_path / "nope"))
    assert result.exit_code == 2
    assert "missing" in result.output


def test_unreadable_source_names_the_file(build, raw_tree):
    bad = raw_tree / "manjilkarki/Dataset/Train/Fake/fake_5.jpg"
    bad.write_bytes(bad.read_bytes()[:200])
    with pytest.raises(ValueError, match=r"fake_5\.jpg"):
        build(raw_tree)


def test_read_manifest_wraps_corrupt_file(tmp_path):
    path = tmp_path / "manifest.parquet"
    path.write_text("junk")
    with pytest.raises(ValueError, match="cannot read manifest"):
        read_manifest(path)


def test_cli_unwritable_output_exits_2(tmp_path, raw_tree, make_config):
    cfg = make_config(raw_tree)
    (tmp_path / "processed").write_text("not a directory")
    result = cli(cfg)
    assert result.exit_code == 2
    assert isinstance(result.exception, SystemExit)
    assert "processed" in result.output


def test_cli_corrupt_existing_manifest_exits_2(tmp_path, raw_tree, make_config):
    cfg = make_config(raw_tree)
    (tmp_path / "processed").mkdir()
    (tmp_path / "processed/manifest.parquet").write_text("junk")
    result = cli(cfg)
    assert result.exit_code == 2
    assert isinstance(result.exception, SystemExit)
    assert "cannot read manifest" in result.output


def test_near_duplicate_cluster_is_one_group_in_one_split(build, raw_tree, near_cluster):
    from spectrum.data.dedup import phash_image

    hashes = []
    for rel in near_cluster:
        with Image.open(raw_tree / rel) as im:
            hashes.append(int(phash_image(im), 16))
    assert max((hashes[0] ^ h).bit_count() for h in hashes) <= 4
    # seed 10 selects 7 of the 10 members, both labels (checked below as a precondition).
    df, _ = build(raw_tree, seed=10, n_train=20, n_val=10, n_test=20)
    members = df.filter(pl.col("orig_path").is_in(near_cluster))
    assert members.height >= 4
    assert set(members["label"]) == {0, 1}
    assert members["group_id"].n_unique() == 1
    assert members["split"].n_unique() == 1


def test_exact_duplicate_is_dropped_by_dedup(build, raw_tree):
    df, _ = build(raw_tree, n_train=20, n_val=10, n_test=20)
    assert "manjilkarki/Dataset/Train/Real/real_dup.jpg" not in set(df["orig_path"])
    assert df["md5"].n_unique() == df.height


def test_md5_shared_between_primary_and_xtest_is_rejected(build, raw_tree):
    df, _ = build(raw_tree)
    picked = df.filter((pl.col("source") == "primary") & (pl.col("label") == 0))["orig_path"]
    xreal = raw_tree / "xhlulu140k/real_vs_fake/real-vs-fake/test/real"
    for i, f in enumerate(sorted(xreal.iterdir())):
        f.write_bytes((raw_tree / picked[i % len(picked)]).read_bytes())
    with pytest.raises(ValueError, match="md5"):
        build(raw_tree)
