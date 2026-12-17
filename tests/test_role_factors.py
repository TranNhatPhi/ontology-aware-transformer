import pytest
import torch
from torch.nn import functional as F

from experiments.diagnose_role_localization import axiom_spans, essential_axioms, trace_model
from experiments.role_factors import TRANSITIONS, compute_loss, score_batch
from paoat.features import encode
from paoat.model import BINDINGS, OAT
from paoat.train import batch


def test_compute_loss_matches_ce_weighted_and_paired():
    torch.manual_seed(0)
    logits = torch.randn(12, 3)
    labels = torch.tensor([0, 2, 0, 1, 2, 1, 2, 0, 2, 2, 1, 2])
    counts = labels.bincount(minlength=3)
    weights = counts.sum() / (3 * counts.float())
    ce = compute_loss(logits, labels, weights, "ce")
    wce = compute_loss(logits, labels, weights, "weighted_ce")
    paired = compute_loss(logits, labels, weights, "paired")
    torch.testing.assert_close(ce, F.cross_entropy(logits, labels))
    assert paired.item() >= wce.item() - 1e-6
    with pytest.raises(ValueError, match="Unsupported loss"):
        compute_loss(logits, labels, weights, "other")


def test_score_batch_breaks_down_transitions():
    labels = torch.tensor([0, 2, 0, 1, 2, 1, 2, 0, 2, 2, 1, 2])
    # First triplet all right; second fails F; third fails O; fourth all right.
    preds = torch.tensor([0, 2, 0, 1, 1, 1, 0, 0, 2, 2, 1, 2])
    logits = F.one_hot(preds, num_classes=3).float() * 5.0
    stat = score_batch(logits, labels, list(TRANSITIONS))
    assert stat["triplets"] == 2
    assert stat["correct"] == 10
    assert stat["by_role"] == [3, 3, 4]
    assert stat["by_transition"]["entailed->unknown"] == dict(n=1, triplets=1, by_role=[1, 1, 1])
    assert stat["by_transition"]["contradicted->unknown"] == dict(n=1, triplets=0, by_role=[1, 0, 1])
    assert stat["by_transition"]["unknown->entailed"] == dict(n=1, triplets=0, by_role=[0, 1, 1])
    assert stat["by_transition"]["unknown->contradicted"] == dict(n=1, triplets=1, by_role=[1, 1, 1])


@pytest.mark.parametrize("binding", BINDINGS)
@pytest.mark.parametrize("mode", ("class", "interaction", "cross"))
def test_trace_model_matches_forward_and_axiom_spans(binding, mode):
    ax = [["sub", ["some", "r1", "E1"], "E2"], ["isa", "E0", "i0"],
          ["isa", "E1", "i1"], ["edge", "r1", "i0", "i1"]]
    q = ["E2", "i0"]
    feat = encode(ax, q, order="set")
    spans = axiom_spans(ax, torch.as_tensor(feat[0]))
    assert len(spans) == len(ax)
    ids, pairs = batch([feat])
    torch.manual_seed(9)
    model = OAT("V3", order="set", readout=mode, symbols="bound", binding=binding).eval()
    traced = trace_model(model, ids, pairs)
    torch.testing.assert_close(traced["logits"], model(ids, pairs), atol=1e-6, rtol=0)
    assert traced["attn_class"].shape == (1, 2, 4, ids.shape[1])
    assert traced["attn_indiv"].shape == (1, 2, 4, ids.shape[1])
    torch.testing.assert_close(traced["attn_class"].sum(-1), torch.ones(1, 2, 4), atol=1e-5, rtol=0)
    if mode == "cross":
        assert traced["cross_attn"].shape == (1, 2, ids.shape[1])
        torch.testing.assert_close(traced["cross_attn"].sum(-1), torch.ones(1, 2), atol=1e-5, rtol=0)
        # Nonzero cross-attention weight only on axiom roots.
        root_mass = sum(traced["cross_attn"][0, :, s.start] for s in spans)
        torch.testing.assert_close(root_mass, torch.ones(2), atol=1e-5, rtol=0)
    else:
        assert traced["cross_attn"] is None


def test_essential_axioms_with_stub_oracle():
    ax = [["sub", "E0", "E1"], ["isa", "E0", "i0"], ["isa", "E2", "i1"]]

    class Stub:
        def label(self, axioms, query):
            return "entailed" if (["sub", "E0", "E1"] in axioms and ["isa", "E0", "i0"] in axioms) else "unknown"

    assert essential_axioms(ax, ["E1", "i0"], "entailed", Stub()) == [0, 1]
    assert essential_axioms(ax, ["E1", "i0"], "unknown", Stub()) == []
