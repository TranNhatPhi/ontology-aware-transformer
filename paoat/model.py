"""Transformer with additive, head-specific structural attention biases."""
import torch
from torch import nn
from torch.nn import functional as F

from .features import ORDERS, ROOT_IDS, SIZES, TOKENS, VOCAB

CHANNELS = {"V0": 0, "V1": 1, "V2": 3, "V3": 4, "C1": 4}
READOUTS = ("cls", "class", "individual", "dual", "interaction", "cross")
BINDINGS = ("pre", "post")
PRESETS = {"tiny": dict(width=64, heads=4, layers=2),
           "full": dict(width=256, heads=4, layers=6)}


def peer_weights(ids, dtype):
    """Uniform distribution over other mentions of each name, including the query."""
    named = ids >= VOCAB["E0"]
    peers = (ids[:, :, None] == ids[:, None, :]) & named[:, :, None]
    peers.diagonal(dim1=1, dim2=2).fill_(False)
    return peers.to(dtype) / peers.sum(-1, keepdim=True).clamp_min(1)


def axiom_layout(ids):
    """Keep positions 0..3 for the query. Each prefix tree restarts at 4."""
    index = torch.arange(ids.shape[1], device=ids.device)
    sub, isa, edge = ROOT_IDS
    root = (ids == sub) | (ids == isa) | (ids == edge)
    starts = torch.where(root, index, 0).cummax(dim=1).values
    position = torch.where(starts > 0, 4 + index - starts, index)
    real = (starts > 0) & (ids != 0)
    same = (starts[:, :, None] == starts[:, None, :]) & real[:, :, None] & real[:, None, :]
    return position.masked_fill(ids == 0, 0), same


def query_pool(x, ids, mode, layout=None):
    """Pool contextual states without adding parameters to the classifier."""
    if mode in ("cls", "class", "individual"):
        return x[:, {"cls": 0, "class": 2, "individual": 3}[mode]]
    pair = x[:, 2:4]
    dual = pair.mean(1)
    if mode == "dual":
        return dual
    q = F.layer_norm(pair, (x.shape[-1],))
    if mode == "interaction":
        return dual + q[:, 0] * q[:, 1]
    if mode != "cross":
        raise ValueError(f"Unsupported readout: {mode}")
    # One key/value per axiom. Local position 4 marks its root. Keep a
    # zero-valued fallback for an empty ontology to avoid softmax(-inf).
    position, same = layout if layout is not None else axiom_layout(ids)
    root = position.eq(4)
    weights = same.to(x.dtype) / same.sum(-1, keepdim=True).clamp_min(1)
    memory = F.layer_norm(torch.bmm(weights, x), (x.shape[-1],))
    mask = root.clone()
    mask[:, 0] = ~root.any(dim=1)
    scores = torch.bmm(q, memory.transpose(1, 2)) * (x.shape[-1] ** -0.5)
    attn = scores.masked_fill(~mask[:, None], -torch.inf).softmax(-1)
    return dual + torch.bmm(attn, memory).mean(1)


class Block(nn.Module):
    def __init__(self, width, heads, dropout):
        super().__init__()
        self.heads = heads
        self.norm1 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.out = nn.Linear(width, width)
        self.drop = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(width)
        self.ff = nn.Sequential(nn.Linear(width, width * 4), nn.GELU(),
                                nn.Dropout(dropout), nn.Linear(width * 4, width))

    def forward(self, x, bias):
        b, n, d = x.shape
        qkv = self.qkv(self.norm1(x)).reshape(b, n, 3, self.heads, d // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind()
        values = F.scaled_dot_product_attention(
            q, k, v, attn_mask=bias, dropout_p=self.drop.p if self.training else 0.0)
        x = x + self.drop(self.out(values.transpose(1, 2).reshape(b, n, d)))
        return x + self.drop(self.ff(self.norm2(x)))


class OAT(nn.Module):
    def __init__(self, version, width=64, heads=4, layers=2, dropout=0.1, max_len=512,
                 order="sequence", readout="cls", symbols="id", binding="pre"):
        super().__init__()
        if order not in ORDERS:
            raise ValueError(f"Unsupported order: {order}")
        self.order = order
        if symbols not in ("id", "shared", "bound"):
            raise ValueError(f"Unsupported symbol mode: {symbols}")
        if symbols != "id" and (order != "set" or version == "C1"):
            raise ValueError("Shared symbols require order=set and exclude name-hashed C1")
        self.symbols = symbols
        if binding not in BINDINGS:
            raise ValueError(f"Unsupported binding: {binding}")
        if binding != "pre" and symbols != "bound":
            raise ValueError("Non-default binding requires symbols=bound")
        self.binding_mode = binding
        if readout not in READOUTS:
            raise ValueError(f"Unsupported readout: {readout}")
        self.readout_mode = readout
        self.readout_index = {"cls": 0, "class": 2, "individual": 3}.get(readout)
        if order == "set":
            # Shared by every variant, including V0 and C1. Keep the group
            # identity while allowing communication across axioms.
            self.within = nn.Parameter(torch.ones(heads))
        self.tokens = nn.Embedding(len(TOKENS), width, padding_idx=0)
        if symbols != "id":
            # Sample the full table first to keep the other layers seed-aligned with V3.
            fixed = VOCAB["E0"]
            representatives = [*range(fixed), fixed, VOCAB["i0"], VOCAB["r0"]]
            lookup = [i if i < fixed else fixed + "Eir".index(t[0])
                      for i, t in enumerate(TOKENS)]
            self.register_buffer("lookup", torch.tensor(lookup), persistent=False)
            self.tokens = nn.Embedding.from_pretrained(
                self.tokens.weight.detach()[representatives], freeze=False, padding_idx=0)
        if symbols == "bound":
            self.binding = nn.Parameter(torch.ones(layers))
        self.position = nn.Embedding(max_len, width)
        self.blocks = nn.ModuleList(Block(width, heads, dropout) for _ in range(layers))
        self.readout = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 3))
        # One lookup per channel, shared across layers. Each head gets its own value.
        # Learn the original eight directions only. Combined directions are
        # derived at lookup, so existing checkpoints remain loadable.
        self.tables = nn.ModuleList(nn.Embedding(8 if i == 1 else size, heads, padding_idx=0)
                                    for i, size in enumerate(SIZES[:CHANNELS[version]]))
        self.scales = nn.Parameter(torch.ones(len(self.tables)))
        for table in self.tables:
            nn.init.normal_(table.weight, std=0.1)
            with torch.no_grad():
                table.weight[0].zero_()

    def forward(self, ids, pairs):
        if ids.size(1) > self.position.num_embeddings:
            raise ValueError("Input exceeds max_len. Refusing to truncate axioms.")
        if self.order == "set":
            position, same = axiom_layout(ids)
        else:
            position = torch.arange(ids.size(1), device=ids.device)
        x = self.tokens(ids if self.symbols == "id" else self.lookup[ids]) + self.position(position)
        if self.symbols == "bound":
            peers = peer_weights(ids, x.dtype)
        bias = x.new_zeros((ids.size(0), 1, 1, ids.size(1)))
        bias.masked_fill_(ids[:, None, None, :] == 0, float("-inf"))
        if self.order == "set":
            bias = bias + same[:, None] * self.within[None, :, None, None]
        for i, table in enumerate(self.tables):
            weight = table.weight
            if i == 1:
                both = (weight[2::2] + weight[3::2]) / 2
                weight = torch.cat((weight, both))
            values = F.embedding(pairs[:, i].long(), weight, padding_idx=0)
            bias = bias + self.scales[i] * values.permute(0, 3, 1, 2)
        for layer, block in enumerate(self.blocks):
            if self.symbols == "bound" and self.binding_mode == "pre":
                # Pass positional context first, then contextualized representations.
                x = x + self.binding[layer] * torch.bmm(peers, F.layer_norm(x, (x.size(-1),)))
            x = block(x, bias)
            if self.symbols == "bound" and self.binding_mode == "post":
                # Contextualize tokens inside their axioms before sharing across mentions.
                x = x + self.binding[layer] * torch.bmm(peers, F.layer_norm(x, (x.size(-1),)))
        layout = (position, same) if self.order == "set" else None
        return self.readout(query_pool(x, ids, self.readout_mode, layout))
