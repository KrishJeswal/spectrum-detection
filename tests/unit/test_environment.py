from PIL import features


def test_pillow_jpeg_codec_is_libjpeg_turbo():
    assert features.check_feature("libjpeg_turbo")


def test_libjpeg_turbo_version_is_pinned():
    assert features.version("libjpeg_turbo") == "3.2.0"
