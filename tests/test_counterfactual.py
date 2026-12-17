import copy
from collections import Counter

import pytest
import torch

from experiments.build_counterfactual import apply_edit, options, overlap, signature
from experiments.train_counterfactual import objective, schedule


class Oracle:
    def label(self, axioms, query):
        # Two independent facts can trigger a shared last step.
        if ["sub", "E0", "E1"] not in axioms:
            return "unknown"
        return "entailed" if (["isa", "E0", "i0"] in axioms or
                              ["isa", "E2", "i0"] in axioms and
                              ["sub", "E2", "E0"] in axioms) else "unknown"


def test_alternative_proof_makes_fact_dispensable():
    row = dict(split="train", query=["E1", "i0"], label="entailed", justifications=[[0, 1]],
               base_ontology_id="t", axioms=[["isa", "E0", "i0"], ["sub", "E0", "E1"],
                    ["isa", "E2", "i0"], ["sub", "E2", "E0"]])
    original = copy.deepcopy(row)
    variants = list(options(row, Oracle(), 521, Counter()))
    assert row == original
    assert [v["family"] for v in variants] == ["rule"]
    v = variants[0]
    assert v["cf"]["index"] == 1
    assert signature(v["cf"]["axiom"]) == signature(v["control"]["axiom"])
    for key in ("cf", "control"):
        edit = v[key]
        assert Oracle().label(apply_edit(row["axioms"], edit), row["query"]) == edit["label"]


@pytest.mark.parametrize("split", ["dev", "deep-dev", "pairs"])
def test_heldout_never_augmented(split):
    row = dict(split=split, query=[], axioms=[], label="unknown")
    with pytest.raises(ValueError, match="non-training"):
        list(options(row, None, 521, Counter()))


def test_overlap_respects_binding_and_argument_order():
    held = [dict(ontology_id="d", axioms=[["edge", "r2", "i4", "i5"], ["isa", "E2", "i4"]])]
    same = [["isa", "E0", "i0"], ["edge", "r0", "i0", "i1"]]
    reversed_edge = [same[0], ["edge", "r0", "i1", "i0"]]
    self_loop = [same[0], ["edge", "r0", "i0", "i0"]]
    count, hits = overlap([("same", same), ("reverse", reversed_edge), ("loop", self_loop)], held)
    assert count == 3 and hits == [("same", "d")]


def test_schedule_matches_sources_and_cycles_edits():
    groups = [[[0, 1, 2], [0, 3, 4]], [[5, 6, 7]]]
    first = schedule(groups, 42, 1, False)
    second = schedule(groups, 42, 2, False)
    assert sorted(first) != sorted(second)
    assert schedule(groups, 42, 1, True) == [[a]*3 for a, _, _ in first]


def test_pair_loss_and_gradient():
    labels = torch.tensor([[0, 2, 0], [2, 1, 2]])
    logits = torch.zeros(2, 3, 3, requires_grad=True)
    weights = torch.ones(3)
    loss = objective(logits, labels, weights, True)
    base = objective(logits, labels, weights, False)
    assert loss > base
    (loss-base).backward()
    assert torch.isfinite(logits.grad).all()
    assert logits.grad[0, 1, 2] < 0 and logits.grad[0, 2, 0] < 0
    correct = torch.nn.functional.one_hot(labels, 3).float() * 4
    torch.testing.assert_close(objective(correct, labels, weights, True),
                               objective(correct, labels, weights, False))
