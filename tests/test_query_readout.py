import pytest
import torch
from torch.nn import functional as F

from experiments.compare_rewiring import class_sensitivity, role_profile
from experiments.query_contrasts import alternatives, summarize
from paoat.data import LABELS
from paoat.model import OAT, READOUTS, query_pool
from paoat.predict import load_classifier, prepare
from paoat.train import batch


def inputs():
    a = [["sub", "E0", ["some", "r1", "E1"]], ["isa", "E0", "i1"], ["edge", "r1", "i1", "i0"]]
    b = [["sub", "E21", ["some", "r6", "E0"]], ["isa", "E21", "i0"], ["edge", "r6", "i0", "i3"]]
    return [(a, ["E1","i0"]), (b[::-1], ["E0","i3"]), ([], ["E1","i0"])]


@pytest.mark.parametrize("mode", READOUTS)
def test_query_modes_invariance_padding_and_checkpoint(mode, tmp_path):
    torch.manual_seed(41)
    spec = dict(version="V3", symbols="bound", order="set", readout=mode)
    model = OAT(**spec).eval()
    assert sum(p.numel() for p in model.parameters()) == 135313
    examples = [prepare(ax,q,"V3","set") for ax,q in inputs()]
    data = batch(examples)
    logits = model(*data)
    torch.testing.assert_close(logits[0], logits[1], atol=2e-6, rtol=0)
    torch.testing.assert_close(logits[2], model(*batch([examples[2]]))[0], atol=2e-6, rtol=0)
    assert torch.isfinite(logits).all()
    logits.sum().backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    path = tmp_path/"best.pt"
    torch.save(dict(**spec,preset="tiny",state=model.state_dict()),path)
    restored, _ = load_classifier(path)
    assert restored.readout_mode == mode
    torch.testing.assert_close(logits, restored(*data))


def test_pair_pooling_and_single_axiom_cross():
    torch.manual_seed(7)
    ids, _ = batch([prepare([["isa","E1","i1"]],["E1","i1"],"V3","set")])
    x = torch.randn(1,ids.shape[1],8,requires_grad=True)
    pair = x[:,2:4]
    dual = pair.mean(1)
    lc, li = F.layer_norm(pair,(8,)).unbind(1)
    torch.testing.assert_close(query_pool(x,ids,"class"), x[:,2])
    torch.testing.assert_close(query_pool(x,ids,"individual"), x[:,3])
    torch.testing.assert_close(query_pool(x,ids,"dual"), dual)
    torch.testing.assert_close(query_pool(x,ids,"interaction"), dual + lc*li)
    out = query_pool(x,ids,"cross")
    torch.testing.assert_close(out, dual + F.layer_norm(x[:,4:].mean(1),(8,)))
    out.square().sum().backward()
    assert x.grad[:,:2].count_nonzero()==0
    assert (x.grad[:,2:].abs().sum(-1)>0).all()


def test_equal_initial_state_and_reject_bad_modes():
    def build(mode):
        torch.manual_seed(12)
        return OAT("V3", order="set", readout=mode, symbols="bound").state_dict()
    ref = build("class")
    for name in READOUTS:
        state = build(name)
        assert ref.keys()==state.keys()
        assert all(torch.equal(ref[k],state[k]) for k in ref)
    with pytest.raises(ValueError,match="readout"):
        build("other")


def test_class_sensitivity_requires_the_same_individual():
    cases = [dict(before=[],query=[f"E{i}","i0"],base="a",split="deep-dev",
                  label=y,gold=LABELS[(i+1)%3]) for i,y in enumerate(LABELS)]
    p = torch.eye(3)[:,None,:].expand(-1,2,-1)
    assert class_sensitivity(cases,p) == [dict(base="a",distinct=3,correct=3,spread=1.)]
    cases[1]["query"][1] = "i1"
    with pytest.raises(ValueError,match="three queries"):
        class_sensitivity(cases,p)


def test_individual_pairs_require_different_gold_and_equal_frequency():
    class Oracle:
        def label(self, ax, q):
            return "entailed" if q[1]=="i0" else "unknown"
    row = dict(axioms=[["isa","E0","i0"],["isa","E1","i1"],["isa","E1","i2"],
                       ["isa","E2","i2"]],query=["E0","i0"],label="entailed")
    cases = list(alternatives(row, Oracle()))
    assert len(cases) == 1 and cases[0]["same_roles"]
    assert cases[0]["queries"] == [["E0","i0"],["E0","i1"]]
    scores = torch.eye(3)[torch.tensor([[0,2]])]
    assert summarize(cases,[[0,2]],scores) == dict(n=1,different=1,correct=1,mean_margin=2.)


def test_role_profile_ignores_predicate_name_but_tracks_argument_direction():
    a = [["isa","E1","i0"],["edge","r1","i0","i1"]]
    b = [["isa","E2","i0"],["edge","r2","i0","i3"]]
    c = [["isa","E1","i0"],["edge","r1","i1","i0"]]
    assert role_profile(a,"i0") == role_profile(b,"i0") != role_profile(c,"i0")
