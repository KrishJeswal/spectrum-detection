import re

import numpy as np

from spectrum.landing import DEMO_ANCHOR, dct_basis_mosaic, landing_html


def test_mosaic_holds_the_64_dct_basis_patterns():
    m = dct_basis_mosaic(gap=1)
    assert m.shape == (73, 73)
    tile = lambda u, v: m[1 + u * 9 : 9 + u * 9, 1 + v * 9 : 9 + v * 9]  # noqa: E731
    assert len(np.unique(tile(0, 0))) == 1
    first_row = tile(0, 1)
    assert (first_row == first_row[0]).all()
    assert first_row[0, 0] > first_row[0, -1]
    assert (tile(7, 7) == tile(7, 7).T).all()
    assert m[0].max() == 0
    assert m.min() == 0


def test_landing_has_four_full_sections_and_links_to_the_demo():
    html = landing_html((0.8597, 0.9734), (0.5645, 0.6713))
    assert len(re.findall(r'<section class="sd-sec', html)) == 4
    assert html.count(f'href="#{DEMO_ANCHOR}"') == 2
    assert "Spectrum Detection" in html
    assert "multi-scale DCT and\n      Vision Transformers" in html
    assert "0.86&ndash;0.97" in html
    assert "0.56&ndash;0.67" in html


def test_landing_without_models_states_no_numbers():
    assert "sd-results" not in landing_html()
