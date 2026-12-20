"""All-row causal localization. No matched graphs or edit positions enter this instrument."""

import argparse
import random
from pathlib import Path

from .flan_path import (
    TOKENIZER,
    WEIGHTS,
    canonical,
    digest,
    key,
    load_model,
    question,
    rotate,
)

SIZES = {"train": 128, "calibration": 64}


def probes(role):
    rng = random.Random({"train": 2237141, "calibration": 2237209}[role])
    n = SIZES[role]
    sources = (
        list(range(8)) * (n // 8)
        if role == "train"
        else [rng.randrange(8) for _ in range(n)]
    )
    rng.shuffle(sources)
    for i, x in enumerate(sources):
        row = rng.sample(range(8), 8)
        alt = [(v + rng.randint(1, 7)) % 8 for v in row]
        other = rng.sample([j for j in range(8) if j != x], 3)
        yield {
            "id": f"{role}-{i:03}",
            "source": x,
            "row": row,
            "alt": alt,
            "other": other,
        }


def prompts(c):
    row = c["row"]
    tables = [row] + [row[:i] + [v] + row[i + 1 :] for i, v in enumerate(c["alt"])]
    return [question(t, c["source"]) for t in tables]


def capture_batch(net, tok, cases):
    import torch

    batch = len(cases)
    words = [prompts(c) for c in cases]
    ids = torch.tensor([[tok.encode(w) + [1] for w in row] for row in words])
    digits = torch.tensor([tok.encode(str(i))[0] for i in range(1, 9)])
    diff = ids[:, 1:] != ids[:, :1]
    if not (diff.sum(-1) == 1).all():
        raise ValueError("expected one value-token edit per probe")
    pos = diff.nonzero()[:, 2].reshape(batch, 8, 1)
    b = torch.arange(batch)[:, None, None]
    a = torch.arange(1, 9)[None, :, None]
    for which, cols in (("row", 0), ("alt", a)):
        actual = ids[b, cols, pos].squeeze(-1)
        if not torch.equal(actual, digits[torch.tensor([c[which] for c in cases])]):
            raise ValueError("digit mismatch")
    store = {}

    def states(x):
        return x.view(batch, 9, ids.shape[-1], -1)

    def record(module, args, output):
        store["donor"] = states(output[0])[b, a, pos].clone()

    def intervene(module, args, output):
        hidden = output[0].clone()
        bank = states(hidden)
        initial = bank[b, a, pos]
        replacement, dose = rotate(initial, store["donor"])
        bank[b, a, pos] = replacement
        after = bank[b, a, pos].double()
        store["dose"] = dose
        store["actual"] = (after - initial.double()).norm(dim=-1).squeeze(-1)
        store["radius"] = (
            (after.norm(dim=-1) / initial.double().norm(dim=-1) - 1).abs().amax((1, 2))
        )
        return (hidden, *output[1:])

    def run(tokens, hook):
        handle = net.encoder.block[5].register_forward_hook(hook)
        try:
            return net(
                input_ids=tokens.reshape(batch * 9, -1),
                decoder_input_ids=torch.zeros(batch * 9, 1, dtype=torch.long),
            ).logits.view(batch, 9, -1)
        finally:
            handle.remove()

    with torch.inference_mode():
        orig = run(ids, record)
        patch = run(ids[:, :1].expand_as(ids).contiguous(), intervene)
        error = (orig[:, 0] - patch[:, 0]).abs().amax(-1)
        if (
            orig.size(-1) != 32128
            or not torch.isfinite(orig).all()
            or not torch.isfinite(patch).all()
            or error.max() > 1e-4
            or store["radius"].max() > 1e-5
            or (store["actual"] / store["dose"][:, None] - 1).abs().max() > 1e-5
        ):
            raise ValueError("full head, radius or displacement mismatch")
        scores = torch.stack((orig[:, :, digits], patch[:, :, digits]), 1)
    for i, c in enumerate(cases):
        yield {
            "probe": key(c),
            "prompt": key(words[i]),
            "layer": 6,
            "dose": store["dose"][i].item(),
            "measured": store["actual"][i].tolist(),
            "radius": store["radius"][i].item(),
            "head_error": error[i].item(),
            "logits": scores[i].tolist(),
        }


def capture(weights, tokenizer, out):
    import torch

    torch.set_num_threads(3)
    net, tok = load_model(weights, tokenizer)
    out.mkdir(parents=True, exist_ok=False)
    for role in ("calibration", "train"):
        cases = list(probes(role))
        path = out / (role + ".jsonl")
        with path.open("x") as f:
            for i in range(0, len(cases), 2):
                for r in capture_batch(net, tok, cases[i : i + 2]):
                    print(canonical(r), file=f)
                f.flush()
                print(role, i + 2, len(cases), flush=True)
    meta = {
        "teacher": "FLAN-T5-base",
        "weights": WEIGHTS,
        "tokenizer": TOKENIZER,
        "layer": 6,
        "parameters": sum(p.numel() for p in net.parameters()),
        "instrument": digest(__file__),
        "base": digest(Path(__file__).with_name("flan_path.py")),
        "captures": {name: digest(out / (name + ".jsonl")) for name in SIZES},
    }
    (out / "manifest.json").write_text(canonical(meta) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("weights", "tokenizer", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    capture(**vars(parser.parse_args()))
