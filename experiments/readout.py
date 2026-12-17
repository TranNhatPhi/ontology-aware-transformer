"""Diagnostic only. Run from repo root with python -m experiments.readout.

Uses the existing 240-row smoke file, never creates data or saves checkpoints.
Index 0 is CLS, index 2 is the queried class. Report fixed epochs, no tuning.
"""
import torch

from paoat.train import batch, metrics
from paoat.features import encode
from paoat.data import load, LABELS
from paoat.model import OAT, PRESETS


def pack(rows):
    ids, pairs = batch([encode(r['axioms'], r['query']) for r in rows])
    targets = torch.tensor([LABELS.index(r['label']) for r in rows], device='cuda')
    return ids.cuda(), pairs.cuda(), targets


def forward(model, ids, pairs, idx):
    # The final readout uses only row 0. Copy row 2 there after the last
    # block so the attention and the number of parameters stay unchanged.
    if idx == 0:
        return model(ids, pairs)

    def move(block, inputs, out):
        return torch.cat((out[:, idx:idx+1], out[:, 1:]), dim=1)

    hook = model.blocks[-1].register_forward_hook(move)
    try:
        return model(ids, pairs)
    finally:
        hook.remove()


@torch.no_grad()
def report(model, idx, data, splits):
    model.eval()
    scores = {}
    for name, (ids, pairs, _) in data.items():
        logits = torch.cat([forward(model, ids[i:i+16], pairs[i:i+16], idx)
                            for i in range(0, len(ids), 16)])
        pred = logits.argmax(-1)
        s = metrics(splits[name], pred.tolist())
        scores[name] = round(s.get('macro_f1', s.get('both_correct')), 3)
        if name != 'pairs':
            triples = pred.reshape(-1, 3)
            scores[name+'-varied'] = int((triples != triples[:, :1]).any(dim=1).sum())
    return scores


def main():
    torch.set_num_threads(2)
    splits = load('data/generated/smoke.jsonl')
    if {s: len(rows) for s, rows in splits.items()} != {
        'train': 144, 'dev': 36, 'deep-dev': 36, 'pairs': 24
    }:
        raise ValueError('This diagnostic requires the original 240-row smoke file')
    for name, rows in splits.items():
        if name != 'pairs':
            for i in range(0, len(rows), 3):
                if len({r['ontology_id'] for r in rows[i:i+3]}) != 1:
                    raise ValueError('Expected consecutive triples from each ontology')
    data = {s: pack(rows) for s, rows in splits.items()}
    for seed in [42, 43, 44]:
        for idx in [0, 2]:
            torch.manual_seed(seed)
            m = OAT('V3', **PRESETS['tiny']).cuda()
            opt = torch.optim.AdamW(m.parameters(), lr=0.0005)
            ids, pairs, y = data['train']
            for epoch in range(30):
                m.train()
                for sub in torch.randperm(len(y)).split(16):
                    opt.zero_grad(set_to_none=True)
                    logits = forward(m, ids[sub], pairs[sub], idx)
                    loss = torch.nn.functional.cross_entropy(logits, y[sub])
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.)
                    opt.step()
                if epoch + 1 in (2, 30):
                    print(seed, idx, epoch + 1, report(m, idx, data, splits), flush=True)


if __name__ == "__main__":
    main()
