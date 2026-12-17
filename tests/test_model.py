import numpy as np
import pytest
import torch

from paoat.features import OPS, SIZES, encode
from paoat.model import OAT, CHANNELS
from paoat.train import batch, metrics
from paoat.predict import normalize

AXIOMS = [("sub", ("and", "E1", "E2"), "E3"), ("isa", "E1", "i0")]
QUERY = ("E3", "i0")


def test_normalize_without_collision():
    assert normalize(AXIOMS, QUERY) == (AXIOMS, QUERY)
    axioms, query = normalize([("isa", "Cat", "Tom"), ("sub", "Cat", "E0")],
                              ("E0", "Tom"))
    assert axioms == [("isa", "E1", "i0"), ("sub", "E1", "E0")]
    assert query == ("E0", "i0")


def test_tree_and_graph():
    ids, p = encode(AXIOMS, QUERY)
    # CLS query E3 i0 sub and E1 E2 E3 isa E1 i0
    assert len(ids) == 12
    assert (p[3, 6, 7]-1) // 36 == OPS.index("and")
    assert (p[3, 6, 8]-1) // 36 == OPS.index("sub")
    assert p[3, 6, 10] == 0
    assert p[0, 6, 10] == 1
    assert p[0, 2, 3] == 3
    assert (p[1, 6, 8], p[1, 8, 6]) == (2, 3)
    for plane, size in zip(p, SIZES):
        assert plane.min() >= 0 and plane.max() < size


def test_control_shuffles_only_syntax():
    ids, p = encode(AXIOMS, QUERY)
    other, c = encode(AXIOMS, QUERY, shuffle=True)
    assert np.array_equal(ids, other)
    assert np.array_equal(p[:3], c[:3])
    assert not np.array_equal(p[3], c[3])
    assert np.array_equal(np.sort(p[3].ravel()), np.sort(c[3].ravel()))
    assert np.array_equal(c, encode(AXIOMS, QUERY, shuffle=True)[1])


@pytest.mark.parametrize("version", CHANNELS)
def test_padding_gradients_and_bias(version):
    torch.manual_seed(7)
    model = OAT(version, width=16, layers=2, dropout=0)
    small = encode(AXIOMS, QUERY, version == "C1")
    large = encode(AXIOMS + [("isa", "E2", "i0")], QUERY, version == "C1")
    logits = model(*batch([small, large]))
    assert logits.shape == (2, 3)
    torch.testing.assert_close(logits[:1], model(*batch([small])), atol=1e-5, rtol=1e-5)
    logits[:, 0].sum().backward()
    for table in model.tables:
        assert table.weight.grad.abs().sum() > 0


def test_same_parameter_count():
    def count(version):
        return sum(p.numel() for p in OAT(version).parameters())
    assert count("V2") < count("V3") == count("C1")


def test_metrics():
    rows = [dict(label=l) for l in ("entailed", "contradicted", "unknown")]
    assert metrics(rows, [0, 1, 2])["macro_f1"] == 1
    assert metrics(rows, [0, 0, 0])["macro_f1"] == pytest.approx(1/6)
    pair = [dict(r, pair_id="a") for r in rows[:2]]
    assert metrics(pair, [0, 0])["both_correct"] == 0
    assert metrics(pair, [0, 1])["both_correct"] == 1
