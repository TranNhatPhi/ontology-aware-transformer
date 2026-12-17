import pytest
import torch
from torch.nn import functional as F

from experiments.role_swaps import checked
from paoat.model import BINDINGS, OAT, READOUTS, peer_weights
from paoat.predict import load_classifier, prepare
from paoat.train import batch


def sample_inputs():
    a = [["sub", ["some", "r1", "E1"], "E2"], ["isa", "E0", "i0"],
         ["isa", "E1", "i1"], ["edge", "r1", "i0", "i1"]]
    b = [["sub", ["some", "r7", "E9"], "E4"], ["isa", "E3", "i5"],
         ["isa", "E9", "i2"], ["edge", "r7", "i5", "i2"]]
    return [(a, ["E2", "i0"]), (b[::-1], ["E4", "i5"]), ([], ["E2", "i0"])]


@pytest.mark.parametrize("mode", READOUTS)
def test_post_binding_invariance_padding_and_checkpoint(mode, tmp_path):
    torch.manual_seed(41)
    spec = dict(version="V3", symbols="bound", order="set", readout=mode, binding="post")
    model = OAT(**spec).eval()
    assert sum(p.numel() for p in model.parameters()) == 135313
    examples = [prepare(ax, q, "V3", "set") for ax, q in sample_inputs()]
    data = batch(examples)
    logits = model(*data)
    torch.testing.assert_close(logits[0], logits[1], atol=2e-6, rtol=0)
    torch.testing.assert_close(logits[2], model(*batch([examples[2]]))[0], atol=2e-6, rtol=0)
    assert torch.isfinite(logits).all()
    logits.sum().backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    path = tmp_path / "best.pt"
    torch.save(dict(**spec, preset="tiny", state=model.state_dict()), path)
    restored, _ = load_classifier(path)
    assert restored.binding_mode == "post"
    torch.testing.assert_close(logits, restored(*data))


def test_legacy_checkpoint_defaults_to_pre_binding(tmp_path):
    torch.manual_seed(17)
    model = OAT("V3", order="set", readout="class", symbols="bound").eval()
    path = tmp_path / "legacy.pt"
    torch.save(dict(version="V3", order="set", readout="class", symbols="bound",
                    preset="tiny", state=model.state_dict()), path)
    restored, _ = load_classifier(path)
    assert restored.binding_mode == "pre"
    data = batch([prepare(ax, q, "V3", "set") for ax, q in sample_inputs()[:2]])
    torch.testing.assert_close(model(*data), restored(*data))


def test_equal_initial_state_and_binding_validation():
    states = {}
    for binding in BINDINGS:
        torch.manual_seed(12)
        states[binding] = OAT("V3", order="set", readout="class",
                              symbols="bound", binding=binding).state_dict()
    assert states["pre"].keys() == states["post"].keys()
    assert all(torch.equal(states["pre"][k], states["post"][k]) for k in states["pre"])
    with pytest.raises(ValueError, match="binding"):
        OAT("V3", order="set", readout="class", symbols="bound", binding="middle")
    with pytest.raises(ValueError, match="bound"):
        OAT("V3", order="set", readout="class", symbols="shared", binding="post")


def test_layer0_peer_signal_breaks_within_role_symmetry_only_in_post():
    # Role-preserving swap on isa arguments keeps every individual's role profile identical.
    ax = [["sub", ["some", "r1", "E1"], "E2"], ["isa", "E0", "i0"],
          ["isa", "E1", "i1"], ["edge", "r1", "i0", "i1"]]
    cf = checked(ax, [[1, 2], [2, 2]], True)
    q = ["E2", "i0"]
    ids, pairs = batch([prepare(ax, q, "V3", "set"), prepare(cf, q, "V3", "set")])
    torch.manual_seed(42)
    pre = OAT("V3", order="set", readout="class", symbols="bound", binding="pre").eval()
    torch.manual_seed(42)
    post = OAT("V3", order="set", readout="class", symbols="bound", binding="post").eval()

    captured = {}
    for name, model in (("pre", pre), ("post", post)):
        def hook(block, args, out, key=name):
            x_in = args[0]
            captured[key] = (x_in.detach(), out.detach())
        handle = model.blocks[0].register_forward_hook(hook)
        try:
            with torch.inference_mode():
                model(ids, pairs)
        finally:
            handle.remove()

    peers = peer_weights(ids, captured["pre"][0].dtype)
    # In pre-binding, layer-0 peer update enters block 0: query individual token (pos 3) is identical.
    torch.testing.assert_close(captured["pre"][0][0, 3], captured["pre"][0][1, 3], atol=1e-6, rtol=0)
    # In post-binding, layer-0 peer update uses block-0 outputs: query individual receives distinct signal.
    post_peer = torch.bmm(peers, F.layer_norm(captured["post"][1], (captured["post"][1].size(-1),)))
    assert (post_peer[0, 3] - post_peer[1, 3]).abs().max().item() > 1e-4
