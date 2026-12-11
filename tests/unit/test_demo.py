import io
import re
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from spectrum.config import Condition
from spectrum.demo import ac_figure, analyse, load_references, radial_figure, score_card
from spectrum.features.dct import dct_features
from spectrum.imageops import degrade, to_square_source
from spectrum.scorer import load_scorer, predict_proba

FIGURES = Path(__file__).parents[2] / "results" / "figures"
SCORER = Path(__file__).parents[2] / "results" / "demo" / "dct_scorer.json"


def face(seed: int = 0, size: int = 300) -> Image.Image:
    return Image.fromarray(
        np.random.default_rng(seed).integers(0, 256, (size, size + 40, 3), dtype=np.uint8)
    )


@pytest.fixture(scope="module")
def refs():
    return load_references(FIGURES)


def test_references_cover_every_committed_condition(refs):
    assert set(refs) == {f"r{r}_q{q}" for r in (32, 64, 128) for q in ("none", "90", "75", "50")}
    ref = refs["r64_q75"]
    assert ref["real_mean"].shape == (64,)
    assert ref["fake_sd"].shape == (64,)
    assert ref["ac_real"].shape == (8, 8)
    assert np.isnan(ref["ac_real"][0, 0])


def test_analyse_uses_the_shared_pipeline(refs):
    cond = Condition(64, 75)
    out = analyse(face(1), cond, refs)
    expected_px = degrade(to_square_source(face(1), 256), cond)
    np.testing.assert_array_equal(out["degraded"], expected_px)
    feats = dct_features(expected_px)
    np.testing.assert_allclose(out["radial"], feats[378:])
    np.testing.assert_allclose(out["ac"][0, 1], feats[0])
    assert np.isnan(out["ac"][0, 0])
    assert out["matched_source"] is True


def test_small_upload_is_degraded_without_upsampling(refs):
    out = analyse(face(2, size=100), Condition(64, None), refs)
    assert out["degraded"].shape == (64, 64, 3)
    assert out["matched_source"] is False


def test_too_small_upload_is_refused(refs):
    with pytest.raises(ValueError, match="at least 128"):
        analyse(face(3, size=90), Condition(128, None), refs)


def test_figures_build(refs):
    out = analyse(face(4), Condition(32, 50), refs)
    assert len(radial_figure(out).axes) == 1
    assert len(ac_figure(out).axes) >= 3


def test_missing_references_explained(tmp_path):
    with pytest.raises(FileNotFoundError, match="report dct"):
        load_references(tmp_path)


def test_app_builds_when_gradio_is_installed(refs):
    pytest.importorskip("gradio")
    from spectrum.demo import build_app

    assert build_app(FIGURES) is not None


def test_cli_demo_run_launches_with_options(monkeypatch):
    import sys
    import types

    from typer.testing import CliRunner

    import spectrum.demo as demo_mod
    from spectrum.cli import app

    seen: dict[str, object] = {}

    class FakeApp:
        def launch(self, **kwargs):
            seen.update(kwargs)

    # CI doesn't install the demo group; the CLI only needs `import gradio` to succeed here.
    monkeypatch.setitem(sys.modules, "gradio", types.ModuleType("gradio"))
    monkeypatch.setattr(
        demo_mod, "build_app", lambda figures: seen.update(figures=figures) or FakeApp()
    )
    monkeypatch.setattr(demo_mod, "launch", lambda app_, **kw: app_.launch(**kw))
    default = Path(__file__).parents[2] / "configs" / "default.yaml"
    result = CliRunner().invoke(app, ["-c", str(default), "demo", "run", "--port", "7861"])
    assert result.exit_code == 0, result.output
    assert seen["server_port"] == 7861
    assert seen["share"] is False
    assert Path(str(seen["figures"])).parts[-2:] == ("results", "figures")


def test_cli_demo_without_gradio_explains(monkeypatch):
    import sys

    from typer.testing import CliRunner

    from spectrum.cli import app

    monkeypatch.setitem(sys.modules, "gradio", None)
    default = Path(__file__).parents[2] / "configs" / "default.yaml"
    result = CliRunner().invoke(app, ["-c", str(default), "demo", "run"])
    assert result.exit_code == 2
    assert "--group demo" in result.output


@pytest.fixture(scope="module")
def scorer():
    model = load_scorer(SCORER)
    assert model is not None, "results/demo/dct_scorer.json is committed"
    return model


def test_analyse_scores_with_the_condition_model(refs, scorer):
    cond = Condition(64, 75)
    out = analyse(face(5), cond, refs, scorer)
    entry = scorer["conditions"]["r64_q75"]
    assert out["score"] == pytest.approx(predict_proba(entry, out["features"]))
    assert 0.0 <= out["score"] <= 1.0
    assert out["verdict"] == ("fake" if out["score"] >= entry["threshold"] else "real")
    assert out["test_auc"] == entry["test_auc"]


def test_analyse_without_scorer_has_no_score(refs):
    out = analyse(face(5), Condition(64, 75), refs, None)
    assert out["score"] is None


def test_score_card_shows_probability_and_context(refs, scorer):
    out = analyse(face(6), Condition(128, None), refs, scorer)
    html = score_card(out)
    assert f"{round(out['score'] * 100)}%" in html
    assert "test AUC" in html
    assert "preliminary" in html.lower()
    assert "No score" in score_card(analyse(face(6), Condition(128, None), refs, None))


def test_preview_shows_the_degraded_face_enlarged():
    from spectrum.demo import preview_image

    shown = preview_image(face(7), "32", "50")
    assert shown is not None
    assert shown.size == (256, 256)
    small = degrade(to_square_source(face(7), 256), Condition(32, 50))
    np.testing.assert_array_equal(np.asarray(shown)[::8, ::8], small)


def test_preview_without_image_or_too_small_is_empty():
    from spectrum.demo import preview_image

    assert preview_image(None, "64", "75") is None
    assert preview_image(face(8, size=90), "128", "none") is None


FUSION = Path(__file__).resolve().parents[2] / "results" / "demo" / "fusion_scorer.json"


class StubEmbedder:
    def __init__(self):
        self.seen: list[tuple[int, ...]] = []

    def __call__(self, degraded):
        self.seen.append(np.asarray(degraded).shape)
        return np.random.default_rng(int(np.asarray(degraded).sum()) % 2**32).normal(size=768)


@pytest.fixture(scope="module")
def fusion():
    model = load_scorer(FUSION)
    assert model is not None, "results/demo/fusion_scorer.json is committed"
    return model


def test_fusion_scorer_covers_every_condition(fusion):
    assert fusion["features"] == "dct+clip"
    assert len(fusion["conditions"]) == 12
    for entry in fusion["conditions"].values():
        assert len(entry["coef"]) == len(entry["mean"]) == len(entry["scale"]) == 442 + 768
        assert 0.0 < entry["threshold"] < 1.0


def test_predict_scores_dct_plus_clip_features_of_the_degraded_face(refs, fusion):
    embedder = StubEmbedder()
    out = analyse(face(7), Condition(64, 75), refs, fusion, embedder)
    assert embedder.seen == [(64, 64, 3)]
    assert 0.0 <= out["score"] <= 1.0
    assert out["radial"].shape == (64,)
    x = np.concatenate([out["features"], embedder(out["degraded"])])
    assert out["score"] == pytest.approx(predict_proba(fusion["conditions"]["r64_q75"], x))
    card = score_card(out)
    assert "DCT + CLIP logistic regression" in card
    assert "most real faces" in card


def test_fusion_scorer_without_embedder_is_refused(refs, fusion):
    with pytest.raises(ValueError, match="CLIP"):
        analyse(face(7), Condition(64, 75), refs, fusion)


def test_clip_embedder_matches_the_pipeline_input_contract():
    from spectrum.demo import ClipEmbedder

    emb = ClipEmbedder(pretrained=False)
    small = np.asarray(face(3, 64).crop((0, 0, 64, 64)))
    out = emb(small)
    assert out.shape == (768,)
    assert np.isfinite(out).all()
    assert np.array_equal(emb(small), out)


def test_default_scorer_prefers_the_evaluated_model(tmp_path):
    from spectrum.demo import default_scorer_path

    figures = tmp_path / "figures"
    (tmp_path / "demo").mkdir()
    assert default_scorer_path(figures).name == "dct_scorer.json"
    (tmp_path / "demo" / "fusion_scorer.json").write_text("{}")
    assert default_scorer_path(figures).name == "fusion_scorer.json"


def test_landing_and_demo_are_separate_pages_with_equal_cards(refs):
    pytest.importorskip("gradio")
    from spectrum.demo import CARD_HEIGHT, build_app

    app = build_app(FIGURES, FUSION, embedder=StubEmbedder())
    import gradio as gr

    cards = [b for b in app.blocks.values() if isinstance(b, gr.Image)]
    assert {b.label for b in cards} == {"Face", "What the model sees"}
    assert {b.height for b in cards} == {CARD_HEIGHT}
    assert [path for path, _, _ in app.pages] == ["", "demo"]
    pages = {path: [b for b in app.blocks.values() if b.page == path] for path in ("", "demo")}
    assert not any(isinstance(b, gr.Image) for b in pages[""])
    assert {b.label for b in pages["demo"] if isinstance(b, gr.Image)} == {
        "Face",
        "What the model sees",
    }
    home = [str(b.value) for b in pages[""] if isinstance(b, gr.HTML)]
    assert any('href="demo"' in v for v in home)
    demo = [str(b.value) for b in pages["demo"] if isinstance(b, gr.HTML)]
    assert any('href="./"' in v for v in demo)


def test_uploads_are_rotated_by_exif_and_flattened_onto_white():
    from spectrum.demo import prepare_upload

    rgba = Image.new("RGBA", (40, 20), (0, 0, 0, 0))
    flat = prepare_upload(rgba)
    assert flat.mode == "RGB"
    assert flat.getpixel((0, 0)) == (255, 255, 255)
    exif = Image.Exif()
    exif[0x0112] = 6  # rotate 90 degrees clockwise to display
    tall = Image.new("RGB", (40, 20))
    buf = io.BytesIO()
    tall.save(buf, format="JPEG", exif=exif)
    assert prepare_upload(Image.open(io.BytesIO(buf.getvalue()))).size == (20, 40)


def test_transparent_upload_reaches_the_model_on_white(refs, fusion, tmp_path):
    pytest.importorskip("gradio")
    import gradio as gr
    from gradio.data_classes import ImageData

    from spectrum.demo import build_app

    app = build_app(FIGURES, FUSION, embedder=StubEmbedder())
    inputs = [b for b in app.blocks.values() if isinstance(b, gr.Image) and b.label == "Face"]
    png = tmp_path / "cutout.png"
    Image.new("RGBA", (300, 300), (0, 0, 0, 0)).save(png)
    uploaded = inputs[0].preprocess(ImageData(path=str(png)))
    assert isinstance(uploaded, Image.Image)
    out = analyse(uploaded, Condition(64, None), refs, fusion, StubEmbedder())
    assert (out["degraded"] == 255).all()


def test_only_the_height_unit_uses_the_viewport():
    # Any other vh length makes the Space's auto-resized iframe grow without end.
    from spectrum.demo import CARD_HEIGHT, CSS, HEAD

    assert re.findall(r"[\d.]+[dsl]?vh\b", CSS + CARD_HEIGHT) == ["1vh"]
    assert "sd-embedded" in HEAD


def test_launch_disables_ssr_even_when_the_environment_enables_it(monkeypatch):
    pytest.importorskip("gradio")
    from spectrum.demo import launch

    monkeypatch.setenv("GRADIO_SSR_MODE", "true")
    seen: dict[str, object] = {}

    class FakeApp:
        def launch(self, **kwargs):
            seen.update(kwargs)

    launch(FakeApp(), server_port=7861)
    assert seen["ssr_mode"] is False
    assert seen["server_port"] == 7861
    favicon = seen["favicon_path"]
    assert isinstance(favicon, str | Path)
    assert Path(favicon).is_file()
