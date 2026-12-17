from collections import Counter
import copy

import pytest
import torch

from experiments.audit_rewiring import verify
from experiments.build_rewiring import allocate, candidates, swap
from experiments.compare_rewiring import score_triples
from experiments.train_rewiring import schedule
from paoat.evidence import leaves


def test_swap_preserves_symbols_and_does_not_edit_rules_or_source():
    ax = [["isa", "E0", "i0"], ["edge", "r1", "i1", "i2"], ["sub", "E0", "E1"]]
    source = copy.deepcopy(ax)
    result = swap(ax, [[0,2],[1,3]])
    assert ax == source
    assert result == [["isa", "E0", "i2"], ["edge", "r1", "i1", "i0"], ax[2]]
    assert Counter(leaves(ax)) == Counter(leaves(result))
    verify(ax,result,["E1","i0"])
    for invalid in ([[0,1],[1,2]],[[1,2],[1,3]],[[0,2],[2,2]],[[0,-1],[1,2]]):
        with pytest.raises(ValueError):
            swap(ax,invalid)


def test_null_or_duplicate_rejected():
    ax = [["isa", "E0", "i0"], ["isa", "E1", "i1"], ["isa", "E0", "i1"]]
    for pos in ([[0,2],[1,2]], [[1,2],[2,2]]):
        with pytest.raises(ValueError):
            swap(ax,pos)


def test_reject_heldout_rows_before_calling_oracle():
    r = dict(split="dev",query=["E1","i0"],label="unknown",axioms=[])
    with pytest.raises(ValueError, match="evaluation"):
        candidates(r,r,None,Counter())


def test_selection_groups():
    rows = [dict(base=b) for b in range(12) for _ in range(3)]
    parts = allocate(rows)
    assert parts == allocate(rows)
    assert len(parts["validation"]) == 24
    assert not {r["base"] for r in parts["fit"]} & {r["base"] for r in parts["validation"]}


def test_mixed_assigns_equal_exposure_to_each_variant():
    groups = [[([0,1,2],[0,3,4]),([0,5,6],[0,7,8])], [([9,10,11],[9,12,13])]]
    for seed in (42,43,44):
        counts = Counter()
        for epoch in range(1,21):
            old,new,mixed = (schedule(groups,seed,epoch,a) for a in ("old","swap","mixed"))
            for a,b,c in zip(old,new,mixed,strict=True):
                assert a[0]==b[0]==c[0] and c in (a,b)
                counts[c[1]]+=1
        assert counts=={1:5,3:5,5:5,7:5,10:10,12:10}


def test_joint_requires_correct_control():
    shared = dict(split="deep-dev",row=0,base="base",query=["E0","i0"],
                  before=[],label="entailed")
    cases = [dict(shared,gold="unknown"),dict(shared,gold="entailed")]
    scores = torch.eye(3)[torch.tensor([[0,2],[0,2]])]
    stats = score_triples(cases,[[0,2],[0,2]],scores)
    assert stats["totals"]["cf_correct"]==1
    assert stats["totals"]["joint"]==0
    assert stats["totals"]["control_flips"]==1
