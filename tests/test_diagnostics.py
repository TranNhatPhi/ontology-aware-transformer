from collections import Counter

import pytest
import torch
from torch.nn import functional as F

from experiments.capacity import sample, counts
from experiments.diagnose_attention import attention_row, capture, span
from experiments.diagnose_shortcuts import (break_pair, ceiling, lengths, operators, exchange,
                                            structural_groups)
from experiments.train_counterfactual import objective, loss_weights
from paoat.evidence import leaves
from paoat.features import encode
from paoat.model import OAT
from paoat.train import batch


def test_capacity_sample_is_nested_and_disjoint():
    families = ("entailed","contradicted","rule","fact")
    rows = [dict(base=f"base{i}", variants=[dict(family=k) for k in families]) for i in range(33)]
    selected = sample(rows)
    assert len(set(r["base"] for r in selected)) == 32
    assert sample(rows,16) == selected[:16]
    assert Counter(r["variants"][0]["family"] for r in selected) == {k:8 for k in families}
    with pytest.raises(ValueError):
        sample(rows[:10],16)


def test_capacity_counts_require_all_three():
    logits = torch.eye(3).repeat(2,1)
    labels = torch.tensor([0,1,2,0,0,2])
    assert counts(logits,labels) == dict(correct=5,triplets=1,by_role=[2,1,2])


def test_additive_decomposition():
    torch.manual_seed(41)
    logits = torch.randn(5,3,3)
    labels = torch.tensor([[0,2,0]]*5)
    def loss(arm):
        r,j = loss_weights(arm)
        return objective(logits,labels,torch.ones(3),True,rank_weight=r,js_weight=j)
    ce = loss("augmented")
    assert loss("rank") > ce and loss("js") > ce
    torch.testing.assert_close(loss("paired"), loss("rank")+loss("js")-ce)
    torch.testing.assert_close(loss("paired"), objective(logits,labels,torch.ones(3),True))


def test_attention_matches_sdpa_and_leaves_model_unchanged():
    model = OAT("V3", order="set", symbols="bound", readout="class").eval()
    ax = [["isa","E1","i0"], ["sub",["and","E1","E2"],"E3"]]
    inputs = batch([encode(xs, ["E3","i0"], order="set") for xs in (ax,ax[:1])])
    logits, a = capture(model,inputs)
    torch.testing.assert_close(logits,model(*inputs))
    torch.testing.assert_close(a.sum(-1),torch.ones_like(a.sum(-1)))
    assert a[1,:,:,span(ax,1)].count_nonzero() == 0
    assert all(not block._forward_pre_hooks for block in model.blocks)
    block = model.blocks[0]
    x = torch.randn(2,7,64)
    bias = torch.randn(2,4,7,7)
    q,k,v = block.qkv(block.norm1(x)).reshape(2,7,3,4,16).permute(2,0,3,1,4)
    w = attention_row(block,x,bias,2)
    ref = F.scaled_dot_product_attention(q,k,v,attn_mask=bias)
    torch.testing.assert_close((w.unsqueeze(-2) @ v).squeeze(-2),ref[:,:,2,:])


def test_shortcut_features_and_binding():
    ax = [["sub","E5","E6"],["isa","E1","i0"],["sub",["or","E1","E2"],"E3"]]
    new = break_pair(ax)
    assert new[1] == ["isa","E5","i0"] and ax[1][1] == "E1"
    assert Counter(leaves(ax)) == Counter(leaves(new))
    data = [(ax,"entailed"),(new,"unknown")]
    assert ceiling(data,lengths) == ceiling(data,operators) == 1
    with pytest.raises(ValueError):
        exchange(ax,(0,1),(0,2))


def test_structural_counts_include_the_query():
    rows = [dict(axioms=[["isa", "E1", "i1"]], query=["E1", "i1"]),
            dict(axioms=[["isa", "E3", "i2"]], query=["E3", "i2"]),
            dict(axioms=[["isa", "E3", "i2"]], query=["E4", "i2"])]
    assert structural_groups(rows) == [[0, 1], [2]]
