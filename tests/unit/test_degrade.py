import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from typer.testing import CliRunner

from spectrum.cli import app
from spectrum.config import Config, load_config
from spectrum.data.degrade import (
    DegradeError,
    array_path,
    degrade_all,
    load_condition,
    sidecar_path,
)
from spectrum.data.ingest import build_manifest
from spectrum.data.manifest import id_hash
from spectrum.imageops import degrade

runner = CliRunner()


@pytest.fixture
def built(raw_tree, make_config, tmp_path):
    cfg_path = make_config(raw_tree)
    cfg = load_config(cfg_path)
    df, _ = build_manifest(cfg.paths.raw, cfg.data, workers=1)
    return cfg, df, cfg_path, tmp_path / "processed" / "images"


def run(cfg: Config, df, images: Path, **kw):
    kw.setdefault("workers", 1)
    kw.setdefault("conditions", cfg.conditions)
    return degrade_all(cfg.paths.raw, df, images_dir=images, **kw)


def test_arrays_match_imageops_row_by_row(built):
    cfg, df, _, images = built
    assert set(run(cfg, df, images).values()) == {"written"}
    for cond in cfg.conditions:
        arr = np.load(array_path(images, cond))
        assert arr.dtype == np.uint8
        assert arr.shape == (df.height, cond.resolution, cond.resolution, 3)
        for i, rel in enumerate(df["orig_path"]):
            with Image.open(cfg.paths.raw / rel) as im:
                assert np.array_equal(arr[i], degrade(im, cond)), (cond.id, rel)


def test_sidecar_records_manifest_and_array_hash(built):
    cfg, df, _, images = built
    run(cfg, df, images)
    for cond in cfg.conditions:
        meta = json.loads(sidecar_path(images, cond).read_text(encoding="utf-8"))
        arr = np.load(array_path(images, cond))
        assert meta["condition"] == cond.id
        assert meta["shape"] == list(arr.shape)
        assert meta["dtype"] == "uint8"
        assert meta["manifest_id_sha256"] == id_hash(df["image_id"])
        assert meta["array_sha256"] == hashlib.sha256(arr.tobytes()).hexdigest()


def test_second_run_skips_and_leaves_files_untouched(built):
    cfg, df, _, images = built
    run(cfg, df, images)
    before = {c.id: array_path(images, c).stat().st_mtime_ns for c in cfg.conditions}
    assert set(run(cfg, df, images).values()) == {"present"}
    after = {c.id: array_path(images, c).stat().st_mtime_ns for c in cfg.conditions}
    assert before == after


def test_subset_of_conditions(built):
    cfg, df, _, images = built
    one = cfg.conditions[1]
    assert run(cfg, df, images, conditions=[one]) == {one.id: "written"}
    assert sorted(p.name for p in images.iterdir()) == [f"{one.id}.json", f"{one.id}.npy"]


def test_array_without_sidecar_is_rebuilt(built):
    cfg, df, _, images = built
    cond = cfg.conditions[0]
    run(cfg, df, images, conditions=[cond])
    sidecar_path(images, cond).unlink()
    array_path(images, cond).write_bytes(b"garbage")
    assert run(cfg, df, images, conditions=[cond]) == {cond.id: "written"}
    assert load_condition(images, cond, df).shape[0] == df.height


def test_leftover_tmp_is_replaced(built):
    cfg, df, _, images = built
    cond = cfg.conditions[0]
    images.mkdir(parents=True)
    array_path(images, cond).with_suffix(".npy.tmp").write_bytes(b"partial")
    run(cfg, df, images, conditions=[cond])
    assert not array_path(images, cond).with_suffix(".npy.tmp").exists()


def test_stale_array_refused_without_force(built):
    cfg, df, _, images = built
    cond = cfg.conditions[0]
    run(cfg, df, images, conditions=[cond])
    other = df.reverse()
    with pytest.raises(DegradeError, match=rf"{cond.id}.*--force"):
        run(cfg, other, images, conditions=[cond])
    assert run(cfg, other, images, conditions=[cond], force=True) == {cond.id: "written"}
    assert load_condition(images, cond, other).shape[0] == other.height


def test_changed_source_file_is_named(built):
    cfg, df, _, images = built
    rel = df["orig_path"][3]
    with Image.open(cfg.paths.raw / rel) as im:
        im.save(cfg.paths.raw / rel, quality=20)
    with pytest.raises(DegradeError, match=rf"{rel}.*md5"):
        run(cfg, df, images)
    assert not any(images.glob("*.npy"))


def test_workers_give_identical_bytes(built, tmp_path):
    cfg, df, _, images = built
    run(cfg, df, images, workers=1)
    other = tmp_path / "images2"
    run(cfg, df, other, workers=2)
    for cond in cfg.conditions:
        assert array_path(images, cond).read_bytes() == array_path(other, cond).read_bytes()


def test_load_condition_rejects_other_manifest(built):
    cfg, df, _, images = built
    cond = cfg.conditions[0]
    run(cfg, df, images, conditions=[cond])
    arr = load_condition(images, cond, df)
    assert isinstance(arr, np.memmap)
    with pytest.raises(DegradeError, match="manifest"):
        load_condition(images, cond, df.reverse())


def test_load_condition_missing(built):
    cfg, df, _, images = built
    with pytest.raises(DegradeError, match="not built"):
        load_condition(images, cfg.conditions[0], df)


def cli(cfg_path: Path, *args: str):
    return runner.invoke(app, ["-c", str(cfg_path), "data", *args])


def test_cli_degrade_after_build(built):
    _, _, cfg_path, _ = built
    assert cli(cfg_path, "build", "--workers", "1").exit_code == 0
    first = cli(cfg_path, "degrade", "--workers", "1")
    assert first.exit_code == 0, first.output
    assert first.output.count("written") == 4
    second = cli(cfg_path, "degrade", "--workers", "1", "--cond", "r8_q75")
    assert second.exit_code == 0
    assert second.output.strip() == "r8_q75: present"


def test_cli_unknown_condition_exits_2(built):
    _, _, cfg_path, _ = built
    cli(cfg_path, "build", "--workers", "1")
    result = cli(cfg_path, "degrade", "--cond", "r9_q1")
    assert result.exit_code == 2
    assert "r9_q1" in result.output


def test_cli_without_manifest_exits_2(built):
    _, _, cfg_path, _ = built
    result = cli(cfg_path, "degrade")
    assert result.exit_code == 2
    assert "data build" in result.output


def test_cli_corrupt_manifest_exits_2(built):
    _, _, cfg_path, images = built
    images.parent.mkdir(parents=True)
    (images.parent / "manifest.parquet").write_text("junk")
    result = cli(cfg_path, "degrade")
    assert result.exit_code == 2
    assert isinstance(result.exception, SystemExit)
    assert "cannot read manifest" in result.output
