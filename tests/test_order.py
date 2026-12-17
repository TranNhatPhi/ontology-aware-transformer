"""Set-wise invariance must preserve intra-axiom direction and grouping."""
import itertools
import json

import numpy as np
import pytest
import torch

from paoat.features import encode
from paoat.model import CHANNELS, OAT, PRESETS, axiom_layout
from paoat.predict import load_classifier, prepare
from paoat.train import batch, train
from experiments.axiom_order import permute

AX = [
    ("sub", "E0", ("all", "r0", ("and", "E1", "E2"))),
    ("isa", "E0", "i0"),
    ("edge", "r0", "i0", "i1"),
    ("edge", "r0", "i1", "i0"),
]
Q = ("E1", "i1")


def test_bidirectional_codes_do_not_depend_on_first_edge():
    for a, b, code in [(("sub", "E0", "E1"), ("sub", "E1", "E0"), 8),
                       (AX[2], AX[3], 10)]:
        for order in [[a, b, a], [b, a, a]]:
            ids, pairs = encode(order, Q)
            assert pairs[1, 4 + len(a) - 2, 4 + len(a) - 1] == code
            assert pairs[1, 4 + len(a) - 1, 4 + len(a) - 2] == code
    assert encode([AX[2]], Q)[1][1, 6, 7] == 6
    assert encode([AX[2]], Q)[1][1, 7, 6] == 7


def test_local_positions_padding_and_query():
    ids, _ = batch([encode(AX[1:3], Q), encode(AX, Q)])
    local, group = axiom_layout(ids)
    assert local[0, :11].tolist() == [0, 1, 2, 3, 4, 5, 6, 4, 5, 6, 7]
    assert not group[:, :4].any()
    assert group[0, 4, 6] and not group[0, 4, 8]
    assert not group[0, 11:].any() and not local[0, 11:].any()


@pytest.mark.parametrize("version", CHANNELS)
def test_set_equivariance_all_permutations(version):
    torch.manual_seed(20)
    model = OAT(version, order="set", width=16, layers=2).eval()
    items = [prepare(list(ax), Q, version, "set") for ax in itertools.permutations(AX)]
    assert not np.array_equal(items[0][0], items[-1][0])  # no sorting in this path
    logits = model(*batch(items))
    torch.testing.assert_close(logits, logits[0].expand_as(logits), atol=2e-6, rtol=1e-5)
    # Detect a vacuous constant classifier. Alter the meaning, not just the order.
    modified = [("sub", "E0", ("some", "r0", ("and", "E1", "E2"))), *AX[1:]]
    different = model(*batch([prepare(modified, Q, version, "set")]))
    assert (different[0] - logits[0]).abs().max() > 1e-5
    logits.sum().backward()
    assert model.within.grad.abs().sum() > 0


def test_c1_shuffle_permuted_with_blocks():
    ids, p = encode(AX, Q, True, order="set")
    rev, r = encode(AX[::-1], Q, True, order="set")
    perm = [*range(4), *range(18, 22), *range(14, 18), *range(11, 14), *range(4, 11)]
    np.testing.assert_array_equal(ids[perm], rev)
    np.testing.assert_array_equal(p[:, perm][:, :, perm], r)


@pytest.mark.parametrize("order", ["canonical", "set"])
def test_free_names_duplicate_axioms_and_padding(order):
    obj = json.loads(open("examples/tom.json", encoding="utf-8").read())
    ax = obj["axioms"] + [obj["axioms"][0]]
    q = obj["query"]
    model = OAT("C1", order=order, width=16).eval()
    def run(a):
        return prepare(a, q, "C1", order)
    a = model(*batch([run(ax)]))
    b = model(*batch([run(ax[::-1]), run(ax + [("isa", "Bird", "Jane")])]))
    torch.testing.assert_close(a[0], b[0], atol=2e-6, rtol=1e-5)


def test_legacy_checkpoint_sorted_inference(tmp_path):
    ckpt = tmp_path / "old.pt"
    m = OAT("V3", **PRESETS["tiny"])
    torch.save(dict(version="V3", preset="tiny", state=m.state_dict()), ckpt)
    old, _ = load_classifier(ckpt)
    assert old.order == "sequence"
    sorted_model, version = load_classifier(ckpt, canonical=True)
    a, b = [prepare(ax, Q, version, sorted_model.order) for ax in (AX, AX[::-1])]
    np.testing.assert_array_equal(a[0], b[0])
    np.testing.assert_array_equal(a[1], b[1])


def test_shuffle_stable_and_no_side_effect():
    changed = permute(AX, 2, 2026, "o")
    assert changed == permute(AX, 2, 2026, "o")
    assert changed is not AX and sorted(changed) == sorted(AX)


@pytest.mark.parametrize("order", ["canonical", "set"])
def test_training_roundtrip(tmp_path, monkeypatch, order):
    # Unit fixture, independent of whether generated datasets are installed.
    row = dict(axioms=AX, query=Q, label="entailed", pair_id=None, ontology_id="unit")
    splits = {s: [dict(row, split=s)] for s in ["train", "dev", "deep-dev"]}
    other = [("sub", "E0", ("some", "r0", ("and", "E1", "E2"))), *AX[1:]]
    splits["pairs"] = [dict(row, split="pairs", pair_id="p"),
                       dict(row, split="pairs", pair_id="p", axioms=other, label="unknown")]
    monkeypatch.setattr("paoat.train.load", lambda _: splits)
    monkeypatch.setattr("torch.set_num_threads", lambda n: None)
    train(__file__, tmp_path, ["V3"], "tiny", 1, 16, 42, "cpu",
          order=order, readout="class")
    folder = tmp_path / f"V3-tiny-42-{order}-class"
    model, version = load_classifier(folder / "best.pt")
    assert model.order == order and model.readout_index == 2
    report = json.loads((folder / "metrics.json").read_text())
    assert report["order"] == order and report["readout"] == "class"
    inputs = batch([prepare(a, Q, version, order) for a in [AX, AX[::-1]]])
    logits = model(*inputs)
    torch.testing.assert_close(logits[0], logits[1], atol=2e-6, rtol=1e-5)
