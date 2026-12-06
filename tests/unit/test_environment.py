from PIL import features


def test_pillow_jpeg_codec_is_libjpeg_turbo():
    assert features.check_feature("libjpeg_turbo")
