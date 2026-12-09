import re
from pathlib import Path

from PIL import features


def test_pillow_jpeg_codec_is_libjpeg_turbo():
    assert features.check_feature("libjpeg_turbo")


def test_libjpeg_turbo_version_is_pinned():
    assert features.version("libjpeg_turbo") == "3.2.0"


def test_ci_pins_the_uv_version():
    ci = (Path(__file__).parents[2] / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    step = ci[ci.index("astral-sh/setup-uv@") :]
    assert re.search(r'^\s+version: "\d+\.\d+\.\d+"$', step, re.MULTILINE)
