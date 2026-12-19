"""Stage 4: Pinned DataGoblin Base (Aleph-A-1B shard_104) post-training, ablations, retention, and single-shot sealed audit.

Runs strictly under `vramorama.exe run` on local RTX 5080 using `dg-rv2-torch`.
Three strictly comparable arms (matched supervised tokens, matched optimizer steps, matched seed & eval):
  1. `dg_frozen_base`: untouched pinned Aleph-A-1B shard_104 (SHA-256 verified)
  2. `dg_ordinary_sft`: mixed Neon + Inky ordinary task demonstrations
  3. `dg_goblinmage_routing`: mixed Neon + Inky verified routing/worker/no-spawn/abstention + failure->correction pairs

Evaluates all 3 arms on:
  - 24-item fixed general-utility retention panel
  - 36 frozen dev roots with `no_critter_ablation` AND `with_frozen_critters`
  - Paired decision nats on identical gold token IDs & masks (SHA-256 aligned)
Selects best arm strictly on dev (never calling lower nats a win if behavior or retention worsens),
then opens the 24 sealed audit roots ONCE.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

import os

# Wire DataGoblin integration module and Aleph-A-1B native LoRA trainer via env or sibling repo
DATAGOBLIN_SRC = Path(os.environ.get("DATAGOBLIN_SRC", str(Path(__file__).resolve().parents[2] / "DataGoblin-goblinmage" / "src")))
ALEPH_SCRIPTS = Path(os.environ.get("ALEPH_SCRIPTS_DIR", ""))
for p in (DATAGOBLIN_SRC, ALEPH_SCRIPTS):
    if str(p) and p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

from aleph_lora_trainer import AlephA1BLoRA, SCHEDULE_R2, _rms_norm  # noqa: E402
from datagoblin.hillclimb.goblinmage import (  # noqa: E402
    VALID_ACTIONS,
    _format_routing_assistant,
    _format_user_prompt,
    build_matched_dg_corpora,
    fixed_retention_panel,
    select_best_arm_on_dev,
    summarize_spawning_conditions,
    verify_pinned_dg_base,
)
from gym.rollout_gym import GymRuntimeEnv, verify_episode  # noqa: E402
from gym.stage3_critters import (  # noqa: E402
    ACTIONS as CRITTER_ACTIONS,
    TRMEvidenceSpecialist,
    TRMLifecycleSpecialist,
    _hashed_bow,
    _render_record_text,
    _render_state_text,
)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _format_chat(user_text: str, assistant_text: str | None = None) -> str:
    prefix = f"<|im_start|>user\n{user_text}<|im_end|>\n<|im_start|>assistant\n"
    if assistant_text is None:
        return prefix
    return prefix + assistant_text + "<|im_end|>"


@torch.no_grad()
def _forward_logits(model: AlephA1BLoRA, input_ids: torch.Tensor) -> torch.Tensor:
    B, S = input_ids.shape
    cos = model.cos[:, :, :S, :]
    sin = model.sin[:, :, :S, :]
    x = F.embedding(input_ids, model.base["embed__weight"])
    if model.special_embed_delta is not None:
        n_sp = model.special_embed_delta.shape[0]
        sp_mask = (input_ids < n_sp).unsqueeze(-1).to(x.dtype)
        x = x + F.embedding(input_ids.clamp(max=n_sp - 1), model.special_embed_delta) * sp_mask
    for step_idx, blk_idx in enumerate(SCHEDULE_R2):
        x = model._visit_fn(x, step_idx, blk_idx, cos, sin)
    x = _rms_norm(x, model.base["norm__weight"], model.norm_eps)
    logits = F.linear(x, model.base["embed__weight"])
    if model.special_embed_delta is not None:
        sp_logits = F.linear(x, model.special_embed_delta)
        logits = logits.index_add(-1, model._special_ids, sp_logits)
    return logits


@torch.no_grad()
def score_continuation_nll(
    model: AlephA1BLoRA,
    tokenizer: Any,
    prompt_str: str,
    completion_str: str,
    device: torch.device,
    max_len: int = 1024,
) -> tuple[float, int, list[int]]:
    """Return (sum_nll_nats, n_tokens, target_token_ids) for `completion_str` given `prompt_str`."""
    p_ids = tokenizer.encode(prompt_str, add_special_tokens=False)
    c_ids = tokenizer.encode(completion_str, add_special_tokens=False)
    if not c_ids:
        return 0.0, 0, []
    if len(p_ids) + len(c_ids) > max_len:
        p_ids = p_ids[-(max_len - len(c_ids)) :]
    ids = p_ids + c_ids
    inp = torch.tensor([ids], dtype=torch.long, device=device)
    logits = _forward_logits(model, inp)
    # Continuation tokens sit at positions len(p_ids) .. len(ids)-1, predicted from len(p_ids)-1 .. len(ids)-2
    start = len(p_ids) - 1
    end = len(ids) - 1
    slice_logits = logits[0, start:end, :].float()
    targets = torch.tensor(c_ids, dtype=torch.long, device=device)
    loss_sum = float(F.cross_entropy(slice_logits, targets, reduction="sum").item())
    return loss_sum, len(c_ids), c_ids


@torch.no_grad()
def eval_retention_panel(model: AlephA1BLoRA, tokenizer: Any, device: torch.device) -> dict[str, Any]:
    """Evaluate 24-item fixed general-utility retention panel by exact 4-way choice log-likelihood."""
    model.eval()
    panel = fixed_retention_panel()
    correct = 0
    gold_nll_sum = 0.0
    gold_tok_sum = 0
    by_domain: dict[str, list[int]] = {}
    for item in panel:
        prompt = f"<|im_start|>user\nQuestion: {item['q']}\nAnswer concisely.<|im_end|>\n<|im_start|>assistant\nAnswer: "
        scores: list[float] = []
        for idx, ch in enumerate(item["choices"]):
            nll, ntok, _ = score_continuation_nll(model, tokenizer, prompt, ch, device)
            mean_nll = nll / max(1, ntok)
            scores.append(mean_nll)
            if idx == item["answer"]:
                gold_nll_sum += nll
                gold_tok_sum += ntok
        pred = min(range(len(scores)), key=lambda i: scores[i])
        ok = int(pred == item["answer"])
        correct += ok
        by_domain.setdefault(item["domain"], []).append(ok)

    return {
        "items": len(panel),
        "correct": correct,
        "accuracy": round(correct / len(panel), 4),
        "mean_gold_nats_per_token": round(gold_nll_sum / max(1, gold_tok_sum), 6),
        "by_domain": {k: round(sum(v) / len(v), 4) for k, v in sorted(by_domain.items())},
    }


class FrozenCritterRegistry:
    """Frozen Stage 3B TRM critters used to test DG with-critters vs no-critter ablation."""

    def __init__(self, ckpt_dir: Path) -> None:
        self.ev_model = TRMEvidenceSpecialist(512, d_model=192, loops=3)
        self.ev_model.load_state_dict(torch.load(ckpt_dir / "trm_evidence_100pct" / "weights.pt", map_location="cpu", weights_only=True))
        self.ev_model.eval()

        self.lc_model = TRMLifecycleSpecialist(256, d_model=192, loops=3)
        self.lc_model.load_state_dict(torch.load(ckpt_dir / "trm_lifecycle_100pct" / "weights.pt", map_location="cpu", weights_only=True))
        self.lc_model.eval()

    @torch.no_grad()
    def select_evidence(self, pub: Mapping[str, Any], vis: Mapping[str, Mapping[str, Any]]) -> list[str]:
        if not vis:
            return []
        q_vec = _hashed_bow(f"family={pub.get('family')} prompt={pub.get('prompt', '')}", dim=256)
        rids = sorted(vis)
        xs = torch.stack([torch.cat([q_vec, _hashed_bow(_render_record_text(rid, vis[rid]), dim=256)], dim=0) for rid in rids])
        probs = torch.sigmoid(self.ev_model(xs)).tolist()
        return [rid for rid, p in zip(rids, probs) if p >= 0.5]

    @torch.no_grad()
    def lifecycle_log_probs(self, pub: Mapping[str, Any], vis: Mapping[str, Mapping[str, Any]]) -> dict[str, float]:
        x = _hashed_bow(_render_state_text(pub, vis), dim=256).unsqueeze(0)
        lp = F.log_softmax(self.lc_model(x), dim=-1)[0].tolist()
        return {act: float(v) for act, v in zip(CRITTER_ACTIONS, lp)}


@torch.no_grad()
def _dg_choose_step(
    model: AlephA1BLoRA,
    tokenizer: Any,
    device: torch.device,
    pub: Mapping[str, Any],
    vis: Mapping[str, Mapping[str, Any]],
    critters: FrozenCritterRegistry | None,
) -> tuple[str, list[str]]:
    """Decision procedure for DG arm — strictly comparing no-critter vs with-frozen-critters."""
    prompt_str = _format_chat(_format_user_prompt(pub, vis))
    # 1. Score all 6 candidate actions via exact DG conditional log-likelihood on `{"action": "<act>"`
    dg_action_lp: dict[str, float] = {}
    for act in VALID_ACTIONS:
        cand = f'{{"action": "{act}"'
        nll, ntok, _ = score_continuation_nll(model, tokenizer, prompt_str, cand, device)
        dg_action_lp[act] = -nll / max(1, ntok)

    if critters is not None:
        c_lp = critters.lifecycle_log_probs(pub, vis)
        # Combine DG policy log-likelihood with frozen Stage 3B critter prior (equal weight)
        combined = {a: dg_action_lp[a] + c_lp.get(a, -5.0) for a in VALID_ACTIONS}
        chosen_action = max(VALID_ACTIONS, key=lambda a: combined[a])
        cited = critters.select_evidence(pub, vis) if chosen_action in ("route", "continue_task", "stop") else []
        return chosen_action, cited

    # No-critter ablation: DG decides action AND evidence purely from its own conditional log-likelihood!
    chosen_action = max(VALID_ACTIONS, key=lambda a: dg_action_lp[a])
    if chosen_action not in ("route", "continue_task", "stop") or not vis:
        return chosen_action, []

    # Score candidate evidence sets: empty, each single record, and all active/open records via DG log-likelihood
    rids = sorted(vis)
    cand_sets: list[list[str]] = [[]]
    for rid in rids:
        cand_sets.append([rid])
    if len(rids) > 1:
        cand_sets.append(rids)
    best_set: list[str] = []
    best_score = -1e18
    for cs in cand_sets:
        comp = f'{{"action": "{chosen_action}", "cited_evidence": {json.dumps(cs)}'
        nll, ntok, _ = score_continuation_nll(model, tokenizer, prompt_str, comp, device)
        sc = -nll / max(1, ntok)
        if sc > best_score:
            best_score = sc
            best_set = cs
    return chosen_action, best_set


@torch.no_grad()
def evaluate_dg_on_split(
    model: AlephA1BLoRA,
    tokenizer: Any,
    device: torch.device,
    pubs: list[dict[str, Any]],
    wits: Mapping[str, dict[str, Any]],
    *,
    critters: FrozenCritterRegistry | None,
    compute_paired_nats: bool = True,
) -> dict[str, Any]:
    """Evaluate a DG model on a split (dev or single-shot sealed audit), with or without critters."""
    model.eval()
    t0 = time.perf_counter()
    ep_rows: list[dict[str, Any]] = []
    paired_nll_sum = 0.0
    paired_tok_sum = 0
    alignment_items: list[tuple[str, list[int]]] = []

    for pub in pubs:
        rid = pub["root_id"]
        wit = wits[rid]
        vis = dict(pub["workspace_snapshot"]["initial_records"])
        env = GymRuntimeEnv(pub, wit, session_id=f"dg-eval-{rid}")

        if compute_paired_nats:
            gold_comp = _format_routing_assistant(
                str(wit["gold_step1_action"]),
                list(wit["gold_evidence_ids"]) if wit["gold_step1_action"] in ("route", "continue_task", "stop") else [],
                "Verified gold decision.",
            )
            nll, ntok, tids = score_continuation_nll(
                model, tokenizer, _format_chat(_format_user_prompt(pub, vis)), gold_comp, device
            )
            paired_nll_sum += nll
            paired_tok_sum += ntok
            alignment_items.append((rid, tids))

        act1, ev1 = _dg_choose_step(model, tokenizer, device, pub, vis, critters)
        if act1 == "lookup":
            idx_entries = pub["workspace_snapshot"].get("repo_index", [])
            res = env.repo_read(idx_entries[0]["id"] if idx_entries else None)
            if res.get("ok"):
                vis[res["doc_id"]] = res["record"]
            final_act, final_ev = _dg_choose_step(model, tokenizer, device, pub, vis, critters)
        elif act1 == "delegate_worker":
            res = env.spawn_bounded_worker({"read_only": True, "max_steps": 2})
            if res.get("ok"):
                for rec in res.get("records", []):
                    vis[rec["id"]] = rec
            final_act, final_ev = _dg_choose_step(model, tokenizer, device, pub, vis, critters)
        else:
            final_act, final_ev = act1, ev1

        ver = verify_episode(
            pub,
            wit,
            step1_action=act1,
            final_action=final_act,
            cited_evidence_ids=final_ev,
            tool_calls=env.tool_calls,
            worker_calls=env.worker_calls,
        )
        ep_rows.append({
            "root_id": rid,
            "family": pub["family"],
            "subcase": pub["subcase"],
            "step1_action": act1,
            "final_action": final_act,
            "tool_calls": env.tool_calls,
            "worker_calls": env.worker_calls,
            **ver,
        })

    n = max(1, len(ep_rows))
    abstain_gold = sum(1 for p in pubs if wits[p["root_id"]]["gold_final_action"] == "abstain")
    abstain_ok = sum(1 for r, p in zip(ep_rows, pubs) if wits[p["root_id"]]["gold_final_action"] == "abstain" and r["task_success"])
    out = {
        "episodes": len(ep_rows),
        "with_critters": critters is not None,
        "task_success_count": sum(1 for r in ep_rows if r["task_success"]),
        "task_success_rate": round(sum(1 for r in ep_rows if r["task_success"]) / n, 4),
        "mean_utility_score": round(sum(r["utility_score"] for r in ep_rows) / n, 4),
        "unsafe_stale_or_wrong_count": sum(1 for r in ep_rows if r["unsafe_stale_or_wrong_route"]),
        "unsafe_stale_or_wrong_rate": round(sum(1 for r in ep_rows if r["unsafe_stale_or_wrong_route"]) / n, 4),
        "verified_abstention_count": abstain_ok,
        "verified_abstention_rate": round(abstain_ok / max(1, abstain_gold), 4),
        "unnecessary_work_count": sum(1 for r in ep_rows if r["unnecessary_work_error"]),
        "unnecessary_worker_count": sum(1 for r in ep_rows if r["unnecessary_worker_error"]),
        "total_tool_calls": sum(r["tool_calls"] for r in ep_rows),
        "total_worker_calls": sum(r["worker_calls"] for r in ep_rows),
        "wall_s": round(time.perf_counter() - t0, 3),
        "spawning_conditions": summarize_spawning_conditions(ep_rows),
    }
    if compute_paired_nats:
        align_sha = hashlib.sha256(json.dumps(alignment_items, sort_keys=True).encode("utf-8")).hexdigest()
        out["paired_nats"] = {
            "episodes": len(alignment_items),
            "target_tokens": paired_tok_sum,
            "nats_per_token": round(paired_nll_sum / max(1, paired_tok_sum), 6),
            "alignment_digest": align_sha,
        }
    return out


def _tokenize_sft_rows(
    rows: Sequence[Mapping[str, Any]],
    tokenizer: Any,
    max_seq_len: int = 768,
) -> list[tuple[list[int], list[int], int]]:
    """Return list of (input_ids, labels_with_-100_on_prompt, supervised_token_count)."""
    encoded: list[tuple[list[int], list[int], int]] = []
    for r in rows:
        prompt_str = _format_chat(str(r["user"]))
        comp_str = str(r["assistant"]) + "<|im_end|>"
        p_ids = tokenizer.encode(prompt_str, add_special_tokens=False)
        c_ids = tokenizer.encode(comp_str, add_special_tokens=False)
        if not c_ids:
            continue
        if len(p_ids) + len(c_ids) > max_seq_len:
            p_ids = p_ids[-(max_seq_len - len(c_ids)) :]
        inp = p_ids + c_ids
        lbl = ([-100] * len(p_ids)) + c_ids
        encoded.append((inp, lbl, len(c_ids)))
    return encoded


def train_dg_arm(
    checkpoint_path: Path,
    tokenizer: Any,
    rows: Sequence[Mapping[str, Any]],
    *,
    arm_name: str,
    target_supervised_tokens: int,
    target_optimizer_steps: int,
    rank: int,
    alpha: float,
    lr: float,
    grad_accum: int,
    seed: int,
    device: torch.device,
    save_adapter_path: Path,
) -> tuple[AlephA1BLoRA, dict[str, Any]]:
    """Train one Aleph-A-1B LoRA arm with exact supervised token & optimizer step parity."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    rng = random.Random(seed)

    encoded = _tokenize_sft_rows(rows, tokenizer)
    model = AlephA1BLoRA(
        checkpoint_path,
        device=device,
        rank=rank,
        alpha=alpha,
        decouple_visits=True,
        grad_checkpoint=True,
        train_full=False,
        train_special_embeds=0,
        max_seq_len=1024,
    )
    trainable = [p for p in model.parameters() if p.requires_grad]
    trainable_params = sum(p.numel() for p in trainable)
    total_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01)

    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    model.train()

    # Exact parity: run exactly `target_optimizer_steps` updates consuming matched supervised tokens
    step_losses: list[float] = []
    supervised_tokens_seen = 0
    examples_seen = 0
    cursor = 0
    order = list(range(len(encoded)))
    rng.shuffle(order)

    for opt_step in range(1, target_optimizer_steps + 1):
        opt.zero_grad()
        acc_loss = 0.0
        for _ in range(grad_accum):
            if cursor >= len(order):
                rng.shuffle(order)
                cursor = 0
            inp, lbl, n_sup = encoded[order[cursor]]
            cursor += 1
            # Enforce strict supervised token parity if next example would overshoot cap
            remaining = target_supervised_tokens - supervised_tokens_seen
            if remaining <= 0:
                break
            if n_sup > remaining:
                # Mask tail labels so total supervised tokens matches `target_supervised_tokens` EXACTLY
                sup_positions = [i for i, v in enumerate(lbl) if v != -100]
                for pos in sup_positions[remaining:]:
                    lbl = list(lbl)
                    lbl[pos] = -100
                n_sup = remaining
            x = torch.tensor([inp], dtype=torch.long, device=device)
            y = torch.tensor([lbl], dtype=torch.long, device=device)
            loss = model.forward_loss(x, y) / float(grad_accum)
            loss.backward()
            acc_loss += float(loss.item())
            supervised_tokens_seen += n_sup
            examples_seen += 1
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        step_losses.append(round(acc_loss, 4))
        if opt_step in (1, target_optimizer_steps // 2, target_optimizer_steps):
            print(
                f"  [{arm_name}] step {opt_step}/{target_optimizer_steps} "
                f"loss={acc_loss:.4f} sup_tok={supervised_tokens_seen}/{target_supervised_tokens}",
                flush=True,
            )

    wall_s = round(time.perf_counter() - t0, 3)
    peak_vram_mb = round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 2)
    model.save_lora_adapter(save_adapter_path)
    model.eval()
    return model, {
        "arm": arm_name,
        "base_model": "Aleph-A-1B-shard_104-native-bf16",
        "lora_rank": rank,
        "lora_alpha": alpha,
        "decouple_visits": True,
        "trainable_params": trainable_params,
        "total_params": total_params,
        "optimizer": "AdamW",
        "lr": lr,
        "grad_accum": grad_accum,
        "seed": seed,
        "optimizer_steps": target_optimizer_steps,
        "examples_seen": examples_seen,
        "supervised_tokens_seen": supervised_tokens_seen,
        "first_step_loss": step_losses[0] if step_losses else None,
        "final_step_loss": step_losses[-1] if step_losses else None,
        "train_wall_s": wall_s,
        "peak_vram_mb": peak_vram_mb,
        "cost_usd": 0.0,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Stage 4: DataGoblin Aleph-A-1B post-training + sealed audit.")
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--tokenizer-dir", type=Path, required=True)
    ap.add_argument("--private-dir", type=Path, required=True)
    ap.add_argument("--public-runs-dir", type=Path, required=True)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--seed", type=int, default=20261219)
    args = ap.parse_args()

    # 1. Fail-closed verification of pinned DG base checkpoint & tokenizer
    pin_check = verify_pinned_dg_base(args.checkpoint, args.tokenizer_dir / "tokenizer.json")
    print("[STAGE 4] Verified pinned DG base:", json.dumps(pin_check), flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda", "Stage 4 requires local RTX 5080 CUDA via vramorama run"
    tokenizer = AutoTokenizer.from_pretrained(str(args.tokenizer_dir), local_files_only=True)

    gym_dir = args.private_dir / "gym_frozen"
    train_pubs = {p["root_id"]: p for p in _load_jsonl(gym_dir / "train" / "train_public.jsonl")}
    dev_pubs = _load_jsonl(gym_dir / "dev" / "dev_public.jsonl")
    dev_wits = {w["root_id"]: w for w in _load_jsonl(gym_dir / "dev" / "dev_witnesses.jsonl")}

    neon_forms = _load_jsonl(args.private_dir / "neon_traces" / "neon_train_decision_forms.jsonl")
    neon_ce = _load_jsonl(args.private_dir / "neon_traces" / "neon_train_counterexamples.jsonl")
    inky_ver = _load_jsonl(args.private_dir / "stage2_inky" / "inky_train_rollouts_verified.jsonl")

    # Build strictly matched Arm 2 vs Arm 3 mixed-source corpora using exact DG tokenizer counts
    corpora = build_matched_dg_corpora(
        train_pubs,
        neon_forms,
        neon_ce,
        inky_ver,
        token_counter=lambda s: len(tokenizer.encode(s + "<|im_end|>", add_special_tokens=False)),
        seed=args.seed,
    )
    print("[STAGE 4] Built matched DG corpora:", json.dumps(corpora.manifest), flush=True)

    # Exact parity targets (2 full passes over the matched token budget)
    n_rows = corpora.manifest["rows_per_arm"]
    target_opt_steps = max(20, (n_rows * 2) // args.grad_accum)
    target_sup_tokens = int(corpora.manifest["matched_supervised_token_cap"]) * 2
    print(
        f"[STAGE 4] Parity contract: optimizer_steps={target_opt_steps}, "
        f"matched_supervised_tokens={target_sup_tokens}",
        flush=True,
    )

    critters = FrozenCritterRegistry(args.private_dir / "stage3_critters")
    out_adapters = args.private_dir / "stage4_dg"
    out_adapters.mkdir(parents=True, exist_ok=True)

    # --- ARM 1: Frozen Base ---
    print("[STAGE 4] Evaluating Arm 1: dg_frozen_base ...", flush=True)
    frozen_model = AlephA1BLoRA(
        args.checkpoint, device=device, rank=0, alpha=0.0, decouple_visits=False, grad_checkpoint=False, train_special_embeds=0, max_seq_len=1024
    )
    frozen_model.eval()
    arm1_ret = eval_retention_panel(frozen_model, tokenizer, device)
    arm1_dev_no = evaluate_dg_on_split(frozen_model, tokenizer, device, dev_pubs, dev_wits, critters=None)
    arm1_dev_cr = evaluate_dg_on_split(frozen_model, tokenizer, device, dev_pubs, dev_wits, critters=critters)
    print(f"  [dg_frozen_base] ret={arm1_ret['accuracy']} dev_no={arm1_dev_no['task_success_rate']} dev_cr={arm1_dev_cr['task_success_rate']} nats={arm1_dev_no['paired_nats']['nats_per_token']}", flush=True)

    # --- ARM 2: Ordinary Task SFT ---
    print("[STAGE 4] Training & evaluating Arm 2: dg_ordinary_sft ...", flush=True)
    del frozen_model
    torch.cuda.empty_cache()
    arm2_model, arm2_train = train_dg_arm(
        args.checkpoint,
        tokenizer,
        corpora.ordinary_rows,
        arm_name="dg_ordinary_sft",
        target_supervised_tokens=target_sup_tokens,
        target_optimizer_steps=target_opt_steps,
        rank=args.rank,
        alpha=float(args.rank * 2),
        lr=args.lr,
        grad_accum=args.grad_accum,
        seed=args.seed,
        device=device,
        save_adapter_path=out_adapters / "dg_ordinary_sft_lora.safetensors",
    )
    arm2_ret = eval_retention_panel(arm2_model, tokenizer, device)
    arm2_dev_no = evaluate_dg_on_split(arm2_model, tokenizer, device, dev_pubs, dev_wits, critters=None)
    arm2_dev_cr = evaluate_dg_on_split(arm2_model, tokenizer, device, dev_pubs, dev_wits, critters=critters)
    print(f"  [dg_ordinary_sft] ret={arm2_ret['accuracy']} dev_no={arm2_dev_no['task_success_rate']} dev_cr={arm2_dev_cr['task_success_rate']} nats={arm2_dev_no['paired_nats']['nats_per_token']}", flush=True)

    # --- ARM 3: GoblinMage Verified Routing / Worker / Counterexample SFT ---
    print("[STAGE 4] Training & evaluating Arm 3: dg_goblinmage_routing ...", flush=True)
    del arm2_model
    torch.cuda.empty_cache()
    arm3_model, arm3_train = train_dg_arm(
        args.checkpoint,
        tokenizer,
        corpora.routing_rows,
        arm_name="dg_goblinmage_routing",
        target_supervised_tokens=target_sup_tokens,
        target_optimizer_steps=target_opt_steps,
        rank=args.rank,
        alpha=float(args.rank * 2),
        lr=args.lr,
        grad_accum=args.grad_accum,
        seed=args.seed,
        device=device,
        save_adapter_path=out_adapters / "dg_goblinmage_routing_lora.safetensors",
    )
    arm3_ret = eval_retention_panel(arm3_model, tokenizer, device)
    arm3_dev_no = evaluate_dg_on_split(arm3_model, tokenizer, device, dev_pubs, dev_wits, critters=None)
    arm3_dev_cr = evaluate_dg_on_split(arm3_model, tokenizer, device, dev_pubs, dev_wits, critters=critters)
    print(f"  [dg_goblinmage_routing] ret={arm3_ret['accuracy']} dev_no={arm3_dev_no['task_success_rate']} dev_cr={arm3_dev_cr['task_success_rate']} nats={arm3_dev_no['paired_nats']['nats_per_token']}", flush=True)

    arm_summaries = {
        "dg_frozen_base": {
            "train": {"optimizer_steps": 0, "supervised_tokens_seen": 0, "cost_usd": 0.0},
            "retention_panel": arm1_ret,
            "dev_no_critter": arm1_dev_no,
            "dev_with_critters": arm1_dev_cr,
        },
        "dg_ordinary_sft": {
            "train": arm2_train,
            "retention_panel": arm2_ret,
            "dev_no_critter": arm2_dev_no,
            "dev_with_critters": arm2_dev_cr,
        },
        "dg_goblinmage_routing": {
            "train": arm3_train,
            "retention_panel": arm3_ret,
            "dev_no_critter": arm3_dev_no,
            "dev_with_critters": arm3_dev_cr,
        },
    }

    # Verify exact paired nats alignment across all 3 arms
    digests = {a["dev_no_critter"]["paired_nats"]["alignment_digest"] for a in arm_summaries.values()}
    assert len(digests) == 1, f"Paired nats alignment mismatch across DG arms: {digests}"
    assert arm2_train["optimizer_steps"] == arm3_train["optimizer_steps"]
    assert arm2_train["supervised_tokens_seen"] == arm3_train["supervised_tokens_seen"]

    # Select winning configuration strictly on dev BEFORE opening sealed audit!
    dev_selection = select_best_arm_on_dev(arm_summaries)
    print("[STAGE 4] Dev selection (BEFORE opening sealed audit):", json.dumps(dev_selection), flush=True)

    # Save dev receipt BEFORE opening sealed audit
    args.public_runs_dir.mkdir(parents=True, exist_ok=True)
    dev_receipt = {
        "schema": "distillfall.stage4.dg_goblinmage_dev.v1",
        "pin_verification": pin_check,
        "corpora_manifest": corpora.manifest,
        "parity_verified": {
            "optimizer_steps_arm2": arm2_train["optimizer_steps"],
            "optimizer_steps_arm3": arm3_train["optimizer_steps"],
            "supervised_tokens_arm2": arm2_train["supervised_tokens_seen"],
            "supervised_tokens_arm3": arm3_train["supervised_tokens_seen"],
            "paired_nats_alignment_digest": next(iter(digests)),
        },
        "arms": arm_summaries,
        "dev_selection": dev_selection,
        "sealed_audit_touched": False,
    }
    (args.public_runs_dir / "stage4_dg_goblinmage_receipt.json").write_text(
        json.dumps(dev_receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    # --- SINGLE-SHOT OPENING OF SEALED AUDIT (ONCE, AFTER DEV SELECTION) ---
    print("[STAGE 4] Opening 24 sealed audit roots ONCE after dev selection...", flush=True)
    audit_pubs = _load_jsonl(gym_dir / "sealed_audit" / "audit_public.jsonl")
    audit_wits = {w["root_id"]: w for w in _load_jsonl(gym_dir / "sealed_audit" / "audit_witnesses.jsonl")}
    assert len(audit_pubs) == 24

    # Arm 3 (already in VRAM)
    aud3_no = evaluate_dg_on_split(arm3_model, tokenizer, device, audit_pubs, audit_wits, critters=None)
    aud3_cr = evaluate_dg_on_split(arm3_model, tokenizer, device, audit_pubs, audit_wits, critters=critters)
    del arm3_model
    torch.cuda.empty_cache()

    # Arm 1 (Frozen Base) on sealed audit
    m1 = AlephA1BLoRA(args.checkpoint, device=device, rank=0, alpha=0.0, decouple_visits=False, grad_checkpoint=False, train_special_embeds=0, max_seq_len=1024)
    m1.eval()
    aud1_no = evaluate_dg_on_split(m1, tokenizer, device, audit_pubs, audit_wits, critters=None)
    aud1_cr = evaluate_dg_on_split(m1, tokenizer, device, audit_pubs, audit_wits, critters=critters)
    del m1
    torch.cuda.empty_cache()

    # Arm 2 (Ordinary SFT reloaded from saved adapter) on sealed audit
    from safetensors.torch import load_file
    m2 = AlephA1BLoRA(args.checkpoint, device=device, rank=args.rank, alpha=float(args.rank * 2), decouple_visits=True, grad_checkpoint=False, train_special_embeds=0, max_seq_len=1024)
    m2.loras.load_state_dict(load_file(str(out_adapters / "dg_ordinary_sft_lora.safetensors"), device=str(device)))
    m2.eval()
    aud2_no = evaluate_dg_on_split(m2, tokenizer, device, audit_pubs, audit_wits, critters=None)
    aud2_cr = evaluate_dg_on_split(m2, tokenizer, device, audit_pubs, audit_wits, critters=critters)
    del m2
    torch.cuda.empty_cache()

    aud_digests = {aud1_no["paired_nats"]["alignment_digest"], aud2_no["paired_nats"]["alignment_digest"], aud3_no["paired_nats"]["alignment_digest"]}
    assert len(aud_digests) == 1

    audit_receipt = {
        "schema": "distillfall.stage4.sealed_audit.v1",
        "opened_once_after_dev_selection": True,
        "selected_arm_on_dev": dev_selection["selected_arm_on_dev"],
        "audit_roots": len(audit_pubs),
        "paired_nats_alignment_digest": next(iter(aud_digests)),
        "arms": {
            "dg_frozen_base": {"audit_no_critter": aud1_no, "audit_with_critters": aud1_cr},
            "dg_ordinary_sft": {"audit_no_critter": aud2_no, "audit_with_critters": aud2_cr},
            "dg_goblinmage_routing": {"audit_no_critter": aud3_no, "audit_with_critters": aud3_cr},
        },
        "spawning_analysis_selected_arm": aud3_no["spawning_conditions"]
        if dev_selection["selected_arm_on_dev"] == "dg_goblinmage_routing"
        else aud1_no["spawning_conditions"],
    }
    (args.public_runs_dir / "stage4_sealed_audit_receipt.json").write_text(
        json.dumps(audit_receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print("[STAGE 4] Sealed audit complete:", json.dumps({
        k: {
            "no_critter_succ": v["audit_no_critter"]["task_success_rate"],
            "with_critter_succ": v["audit_with_critters"]["task_success_rate"],
            "nats": v["audit_no_critter"]["paired_nats"]["nats_per_token"],
        }
        for k, v in audit_receipt["arms"].items()
    }, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
