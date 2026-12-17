"""Renaming preserves predictions. Breaking the bindings need not."""
import pytest
import torch

from paoat.features import VOCAB
from paoat.model import OAT, peer_weights
from paoat.predict import load_classifier, prepare
from paoat.train import batch


def test_peer_weights():
    ids = torch.tensor([[VOCAB[t] for t in
                         "CLS query E1 i1 isa E1 i1 sub E1 bottom E2 bottom PAD PAD".split()]])
    w = peer_weights(ids, torch.float32)[0]
    expected = torch.zeros_like(w)
    for i, j, k in [(2, 5, 8), (5, 2, 8), (8, 2, 5)]:
        expected[i, j] = expected[i, k] = 0.5
    expected[3, 6] = expected[6, 3] = 1
    torch.testing.assert_close(w, expected)


def example(a, b, x, y, r):
    return [["isa", a, x], ["sub", ["some", r, a], b],
            ["edge", r, y, x], ["sub", ["and", a, b], "bottom"]], [b, y]


@pytest.mark.parametrize("symbols", ["shared", "bound"])
def test_name_and_order_invariance(symbols):
    torch.manual_seed(7)
    model = OAT("V3", order="set", readout="class", symbols=symbols).eval()
    a, q = example("E0", "E1", "i1", "i2", "r0")
    b, s = example("E63", "E0", "i15", "i1", "r15")
    c, u = example("Cat", "Owner", "Tom", "Liz", "owns")
    inputs = batch([prepare(ax, query, "V3", "set") for ax, query in
                    [(a, q), (b, s), (c[::-1], u), (a[:1], q)]])
    logits = model(*inputs)
    for i in (1, 2):
        torch.testing.assert_close(logits[0], logits[i], rtol=0, atol=1e-6)
    torch.testing.assert_close(logits[-1], model(*batch([prepare(a[:1], q, "V3", "set")]))[0],
                               rtol=0, atol=1e-6)
    logits.sum().backward()
    assert torch.isfinite(model.tokens.weight.grad).all()
    if symbols == "bound":
        assert torch.isfinite(model.binding.grad).all()
        assert model.binding.grad.abs().min() > 0


def test_binding_changes_logits_without_pair_biases():
    # V0 isolates the new mechanism from V3's existing graph and relation channels.
    torch.manual_seed(71)
    data = batch([prepare([["isa", a, "i0"]], ["E1", "i0"], "V0", "set")
                  for a in ("E1", "E2")])
    for mode in ("shared", "bound"):
        model = OAT("V0", order="set", readout="class", symbols=mode).eval()
        a, b = model(*data)
        assert torch.allclose(a, b) == (mode == "shared")


@pytest.mark.parametrize("version,order", [("C1", "set"), ("V3", "canonical")])
def test_exclude_name_dependent_preprocessing(version, order):
    with pytest.raises(ValueError, match="order=set"):
        OAT(version, order=order, symbols="bound")


@pytest.mark.parametrize("mode", ["id", "shared", "bound"])
def test_seed_alignment_and_checkpoint(tmp_path, mode):
    torch.manual_seed(42)
    reference = OAT("V3", order="set", readout="class")
    torch.manual_seed(42)
    model = OAT("V3", order="set", readout="class", symbols=mode).eval()
    for key, param in reference.named_parameters():
        if key != "tokens.weight":
            assert torch.equal(param, model.get_parameter(key))
    path = tmp_path / "best.pt"
    saved = dict(version="V3", order="set", readout="class", preset="tiny",
                 state=model.state_dict())
    if mode != "id":  # Legacy checkpoints lack this metadata.
        saved["symbols"] = mode
    torch.save(saved, path)
    restored, _ = load_classifier(path)
    assert restored.symbols == mode
    ax, query = example("E2", "E3", "i2", "i1", "r1")
    data = batch([prepare(ax, query, "V3", "set")])
    torch.testing.assert_close(restored(*data), model(*data))
