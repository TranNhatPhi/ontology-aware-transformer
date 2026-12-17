from collections import Counter
from copy import deepcopy

import pytest
import torch

from experiments.audit_roles import peer_positions
from experiments.role_capacity import balanced
from experiments.role_swaps import candidates, checked, match, profile
from experiments.train_rewiring import cache, schedule
from experiments.train_roles import validate
from paoat.reasoner import InconsistentOntology

AX = [["isa", "E0", "i0"], ["isa", "E1", "i1"], ["edge", "r1", "i2", "i0"],
      ["edge", "r2", "i1", "i3"], ["sub", "E0", "E2"]]


def test_roles_cover_every_individual():
    # Query individual i0 is untouched in both swaps.
    new = checked(AX, [[2, 2], [3, 2]], True)
    other = checked(AX, [[1, 2], [2, 2]], False)
    assert profile(AX) == profile(new) != profile(other)
    with pytest.raises(ValueError, match="role"):
        checked(AX, [[1, 2], [2, 2]], True)
    with pytest.raises(ValueError, match="role"):
        checked(AX, [[2, 2], [3, 3]], True)


def fixture():
    def edit(y, a, b):
        return dict(positions=[a, b], label=y, shape=sorted((AX[i][0], j) for i, j in (a, b)))
    pools = {True: [edit("unknown", [0, 2], [1, 2]), edit("entailed", [2, 2], [3, 2])],
             False: [edit("unknown", [0, 2], [2, 2]), edit("entailed", [1, 2], [2, 2])]}
    v = match(pools, "entailed", ["contradicted", "unknown", "unknown"])
    assert len(v) == 1
    fields = dict(query=["E2", "i0"], label="entailed", split="train")
    return dict(**fields, row=0, base="base", variants=v), dict(**fields, ontology_id="base", axioms=AX)


def test_identical_exposure_across_role_conditions():
    r, src = fixture()
    validate(r, src, r)
    ids, _, labels, groups = cache([r], [src], "cpu", reference_swap=True)
    a, b = (schedule(groups, 42, 1, arm)[0] for arm in ("old", "swap"))
    assert torch.equal(labels[a], labels[b])
    assert torch.equal(ids[a[0]], ids[b[0]])
    assert not torch.equal(ids[a[1]], ids[b[1]])
    bad = deepcopy(r)
    bad["variants"][0]["reference"]["cf"]["label"] = "contradicted"
    with pytest.raises(ValueError, match="Unpaired"):
        validate(bad, src, r)
    with pytest.raises(ValueError):
        validate(r, dict(src, split="dev"), r)


def test_only_reasoner_inconsistency_is_excluded():
    class Engine:
        def __init__(self, error):
            self.error = error

        def label(self, ax, q):
            if ax == AX:
                return "entailed"
            raise self.error

    _, src = fixture()
    stats = Counter()
    assert candidates(src, Engine(InconsistentOntology()), stats) == {True: [], False: []}
    assert stats["inconsistent"] > 0
    with pytest.raises(RuntimeError, match="timeout"):
        candidates(src, Engine(RuntimeError("timeout")), Counter())
    with pytest.raises(ValueError, match="split"):
        candidates(dict(src, split="deep-dev"), None, Counter())


def test_skip_trivial_renaming_control():
    class Engine:
        def label(self, ax, q):
            return "unknown"

    row = dict(axioms=AX[:2], label="unknown", query=["E2", "i3"],
               split="deep-dev", ontology_id="deep")
    stats = Counter()
    pools = candidates(row, Engine(), stats, strict_only=True)
    assert not pools[True] and stats["isomorphic_control"] == 1


def test_peer_positions_are_weaker_than_roles():
    # isa individual and edge source both have local position 6.
    q = ["E2", "i0"]
    original = peer_positions(AX, q)
    assert original == [6, 7]
    assert original == peer_positions(checked(AX, [[0, 2], [1, 2]], True), q)
    assert original == peer_positions(checked(AX, [[0, 2], [2, 2]], False), q)
    assert original != peer_positions(checked(AX, [[0, 2], [3, 3]], False), q)


def test_balanced_subset_uses_distinct_ontologies():
    rows = [dict(base=i, label=y, variants=[dict(cf=dict(label=z))])
            for i in range(20) for y, z in [("entailed", "unknown"), ("contradicted", "unknown"),
                                           ("unknown", "entailed"), ("unknown", "contradicted")]]
    chosen = balanced(rows)
    assert len({r["base"] for r in chosen}) == 16
    counts = Counter((r["label"], r["variants"][0]["cf"]["label"]) for r in chosen)
    assert set(counts.values()) == {4}
