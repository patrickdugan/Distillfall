"""Optional offline FLAN-T5-base intervention instrument for the BPD permutation gym."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

WEIGHTS = "6138776ddfd940be37e54de8de7d2aee19f658fb267565d8b67e2f11ee7ac786"
TOKENIZER = "d60acb128cf7b7f2536e8f38a5b18a05535c9e14c7a355904270e15b0945ea86"
TAGS = ("base", "causal", "nuisance", "sham", "identity", "patch", "off", "control")
N = 8


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def canonical(obj):
    return json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":"))


def key(obj):
    return hashlib.sha256(canonical(obj).encode()).hexdigest()


def load_model(weights, tokenizer):
    import sentencepiece as sp
    import torch
    from transformers import T5Config, T5ForConditionalGeneration

    if digest(weights) != WEIGHTS or digest(tokenizer) != TOKENIZER:
        raise ValueError("unexpected torchtext FLAN-T5-base asset")
    cfg = T5Config(vocab_size=32128, d_model=768, d_kv=64, d_ff=2048, num_layers=12,
                   num_decoder_layers=12, num_heads=12, feed_forward_proj="gated-gelu",
                   tie_word_embeddings=False, decoder_start_token_id=0, use_cache=False)
    with torch.device("meta"):
        net = T5ForConditionalGeneration(cfg)
    raw = torch.load(weights, map_location="cpu", weights_only=True, mmap=True)
    converted = {"shared.weight": raw["token_embeddings.weight"], "lm_head.weight": raw["lm_head.weight"]}
    if not torch.equal(raw["encoder.token_embeddings.weight"], converted["shared.weight"]):
        raise ValueError("embedding tables differ")
    for side in ("encoder", "decoder"):
        dec = side == "decoder"
        converted[side + ".embed_tokens.weight"] = converted["shared.weight"]
        converted[side + ".final_layer_norm.weight"] = raw[side + ".norm.weight"]
        for i in range(12):
            old, new = f"{side}.layers.{i}.", f"{side}.block.{i}.layer."
            if not i:
                converted[new+"0.SelfAttention.relative_attention_bias.weight"] = raw[
                    old+"self_attn.relative_attention_bias.weight"]
            for j in range(1 + dec):
                a = ("self_attn.", "cross_attn.")[j]
                b = ("0.SelfAttention.", "1.EncDecAttention.")[j]
                for letter in "qkv":
                    converted[new+b+letter+".weight"] = raw[old+a+letter+"_proj_weight"]
                converted[new+b+"o.weight"] = raw[old+a+"out_proj.weight"]
            for j, n in enumerate((1, 3, 2) if dec else (1, 2)):
                converted[new+f"{j}.layer_norm.weight"] = raw[old+f"norm{n}.weight"]
            for k, v in (("wi_0","linear1_0"),("wi_1","linear1_1"),("wo","linear2")):
                converted[new+f"{1+dec}.DenseReluDense.{k}.weight"] = raw[old+v+".weight"]
    if len(raw) + 1 != len(converted):
        raise ValueError("incomplete state conversion")
    net.load_state_dict(converted, strict=True, assign=True)
    net.eval().requires_grad_(False)
    tok = sp.SentencePieceProcessor(model_file=str(tokenizer))
    if any(len(tok.encode(str(i))) != 1 for i in range(1, 9)):
        raise ValueError("ambiguous digit token")
    return net, tok


def lookup(c):
    """A one-hop subproblem. The prefix is privileged teacher context only."""
    x = c["start"]
    pos = c["boundary"] - 1
    for row in c["graph"][:pos]:
        x = row[x]
    maps = [c[name][pos] for name in ("graph", "causal", "nuisance")]
    edits = [[i for i in range(N) if row[i] != maps[0][i]] for row in maps[1:]]
    if any(len(e) != 2 for e in edits) or x not in edits[0] or x in edits[1]:
        raise ValueError("not a BLC-05 matched edit")
    available = [i for i in range(N) if all(i not in e for e in edits)]
    a, b = available[:2]
    sham = maps[0].copy()
    sham[a], sham[b] = sham[b], sham[a]
    return x, [*maps, sham], [*edits, [a, b]]


def question(row, node):
    table = " ; ".join(f"{i+1}: {x+1}" for i, x in enumerate(row))
    return f"Use the table. {table} ; What is the value for {node+1}?"


def rotate(clean, donor):
    """[batch, 3 interventions, 2 edited tokens, width]. Same absolute dose per case."""
    import torch

    a, b = clean.double(), donor.double()
    radius = a.norm(dim=-1, keepdim=True)
    unit = a / radius
    b = b / b.norm(dim=-1, keepdim=True)
    tangent = b - (b*unit).sum(-1, keepdim=True) * unit
    chord = (b-unit).norm(dim=-1, keepdim=True)*radius
    dose = torch.minimum(.65*radius, chord).amin((1,2), keepdim=True)
    cosine = 1 - .5*(dose/radius)**2
    new = radius*(cosine*unit + (1-cosine.square()).sqrt()*tangent/tangent.norm(dim=-1, keepdim=True))
    if not torch.isfinite(new).all() or not (dose > 1e-6).all():
        raise ValueError("degenerate donor")
    return new.to(clean.dtype), dose.flatten()


def measure(net, tok, cases):
    import torch

    tables = [lookup(c) for c in cases]
    prompts = [[question(row,x) for row in maps] for x,maps,_ in tables]
    ids = torch.tensor([[tok.encode(s) + [1] for s in p] for p in prompts])
    targets = torch.tensor([tok.encode(str(i))[0] for i in range(1,9)])
    count = len(cases)
    idx = (ids[:,1:] != ids[:,0:1]).nonzero()
    if idx.shape[0] != 6*count:
        raise ValueError("edits must change exactly two tokens")
    pos = idx[:,2].reshape(count,3,2)
    rows = torch.arange(count)[:,None,None]
    arms = torch.arange(3)[None,:,None]
    original = ids[rows,0,pos]
    expected = torch.tensor([[[maps[0][i] for i in e] for e in edits] for x,maps,edits in tables])
    if not torch.equal(original, targets[expected]):
        raise ValueError("edited tokens are not the two swapped values")
    got = {}

    def record(module, inputs, outputs):
        got["values"] = outputs[0].reshape(count,4,ids.shape[-1],-1)[rows,arms+1,pos].clone()

    def deliver(module, inputs, outputs):
        hidden = outputs[0].clone()
        bank = hidden.view(count,4,ids.shape[-1],-1)
        initial = bank[rows,arms+1,pos]
        patched, dose = rotate(initial, got["values"])
        bank[rows,arms+1,pos] = patched
        measured = bank[rows,arms+1,pos].double()
        got["dose"] = dose
        got["actual"] = (measured - initial.double()).norm(dim=-1)
        got["radius"] = (measured.norm(dim=-1) / initial.double().norm(dim=-1) - 1).abs().amax((1,2))
        return (hidden, *outputs[1:])

    def forward(tokens, hook):
        handle = net.encoder.block[5].register_forward_hook(hook)
        try:
            return net(input_ids=tokens.reshape(count*4,-1),
                       decoder_input_ids=torch.zeros(count*4,1,dtype=torch.long)).logits.reshape(count,4,-1)
        finally:
            handle.remove()

    with torch.inference_mode():
        first = forward(ids,record)
        second = forward(ids[:,0:1].expand_as(ids).contiguous(),deliver)
        logits = torch.cat([first,second],1)
        error = (first[:,0]-second[:,0]).abs().amax(-1)
        if (not torch.isfinite(logits).all() or error.max() > 1e-4 or got["radius"].max() > 1e-5
                or (got["actual"]/got["dose"][:,None,None]-1).abs().max() > 1e-5):
            raise ValueError("identity, dose or radius check failed")
        scores = logits[:,:,targets]
        top = logits.argmax(-1)
    for i,c in enumerate(cases):
        yield dict(case_sha256=key(c), prompt_sha256=key(prompts[i]), layer=6, dose=got["dose"][i].item(),
                   measured=got["actual"][i].tolist(), max_radius_error=got["radius"][i].item(),
                   full_head_error=error[i].item(), scores=dict(zip(TAGS,scores[i].tolist(),strict=True)),
                   top_token=dict(zip(TAGS,top[i].tolist(),strict=True)))


def capture(bank, weights, tokenizer, out, batch=4):
    import torch

    torch.set_num_threads(3)
    net,tok = load_model(weights,tokenizer)
    cases = json.loads(bank.read_text())
    out.mkdir(parents=True,exist_ok=False)
    path = out/"measurements.jsonl"
    with path.open("x") as stream:
        for i in range(0,len(cases),batch):
            for record in measure(net,tok,cases[i:i+batch]):
                print(canonical(record),file=stream)
            stream.flush()
            print(bank.name, min(i+batch,len(cases)), "/",len(cases),flush=True)
    manifest = dict(teacher="FLAN-T5-base", weights=WEIGHTS, tokenizer=TOKENIZER,
                    n_parameters=sum(p.numel() for p in net.parameters()), bank=digest(bank),
                    capture=digest(path), cases=len(cases), instrument=digest(__file__), batch=batch)
    (out/"manifest.json").write_text(canonical(manifest)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bank","weights","tokenizer","out"):
        parser.add_argument("--"+name,type=Path,required=True)
    args = parser.parse_args()
    capture(**vars(args))
