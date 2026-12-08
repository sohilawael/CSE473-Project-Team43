"""Dataset tests: split index files and the image-preparation function."""
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from src.build_subset import load_64

SPLITS = Path(__file__).resolve().parents[1] / "data" / "splits"


def idx(name):
    return np.load(SPLITS / f"{name}_idx.npy")


def test_split_sizes():
    assert (len(idx("train")), len(idx("val")), len(idx("test"))) == (11662, 1296, 500)
    assert len(idx("train_10pct")) == 1166


def test_splits_are_disjoint():
    tr, va, te = (set(idx(n)) for n in ("train", "val", "test"))
    assert not (tr & va) and not (tr & te) and not (va & te)


def test_ten_percent_subset_is_inside_train():
    assert set(idx("train_10pct")) <= set(idx("train"))


def test_load_64_handles_every_colour_mode(tmp_path):
    for mode, shape in [("L", (90, 120)), ("RGB", (90, 120, 3)), ("CMYK", (90, 120, 4))]:
        p = tmp_path / f"{mode}.jpg"
        Image.fromarray(np.zeros(shape, np.uint8), mode).save(p)
        a = load_64(p, Counter())
        assert a.shape == (64, 64, 3) and a.dtype == np.uint8
