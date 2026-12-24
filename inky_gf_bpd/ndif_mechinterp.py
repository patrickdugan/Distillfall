"""Phase C (Mechanistic): API-only NDIF replication of Goodfire cross-loop findings
and BPD INK-BPD-05 RMS-preserving read-edge causal control suite on stock Inkling-2-Mini.

Strictly hosted API only (NDIF remote=True on thinkingmachines/Inkling-2-Mini).
Zero local model weights downloaded; zero local GPU usage.
Never prints or serializes NDIF_API_KEY.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import math
import os
import re
import time
from pathlib import Path
from typing import Any

from . import BASE_HF_REPO, BASE_HF_REVISION, CAMPAIGN_ID

# 16 fresh, benign, root-disjoint single-token prompts (4 per domain), following INK-BPD-05 contract.
# Prompts end with 'Answer: ' so every answer and distractor maps to exactly 1 Inkling-2-Mini token.
NDIF_PROBE_PROMPTS: list[dict[str, str]] = [
    # Family 1: math_logic
    {
        "root_id": "ndif-math-01",
        "family": "math_logic",
        "prompt": "Compute the exact integer: 14 + 29 =\nAnswer: ",
        "correct": "43",
        "distractor": "42",
    },
    {
        "root_id": "ndif-math-02",
        "family": "math_logic",
        "prompt": "Compute the exact integer: 8 * 7 =\nAnswer: ",
        "correct": "56",
        "distractor": "54",
    },
    {
        "root_id": "ndif-math-03",
        "family": "math_logic",
        "prompt": "Compute the exact integer: 95 - 38 =\nAnswer: ",
        "correct": "57",
        "distractor": "67",
    },
    {
        "root_id": "ndif-math-04",
        "family": "math_logic",
        "prompt": "If X > Y and Y > Z, which single letter is smallest (X, Y, or Z)?\nAnswer: ",
        "correct": "Z",
        "distractor": "X",
    },
    # Family 2: structured_annotation
    {
        "root_id": "ndif-ann-01",
        "family": "structured_annotation",
        "prompt": 'Record: {"id":"R1","status":"revoked","qty":40}. Is R1 active? Reply Yes or No.\nAnswer: ',
        "correct": "No",
        "distractor": "Yes",
    },
    {
        "root_id": "ndif-ann-02",
        "family": "structured_annotation",
        "prompt": 'Record: {"id":"R2","status":"active","qty":12}. Is R2 active? Reply Yes or No.\nAnswer: ',
        "correct": "Yes",
        "distractor": "No",
    },
    {
        "root_id": "ndif-ann-03",
        "family": "structured_annotation",
        "prompt": 'Record: {"id":"R3","status":"superseded","tier":"gold"}. Should R3 be cited as current? Reply Yes or No.\nAnswer: ',
        "correct": "No",
        "distractor": "Yes",
    },
    {
        "root_id": "ndif-ann-04",
        "family": "structured_annotation",
        "prompt": 'Record: {"id":"R4","status":"active","verified":true}. Is R4 verified? Reply Yes or No.\nAnswer: ',
        "correct": "Yes",
        "distractor": "No",
    },
    # Family 3: multi_doc_evidence
    {
        "root_id": "ndif-mdoc-01",
        "family": "multi_doc_evidence",
        "prompt": "Doc D1 (revoked): lead=Alice. Doc D2 (active): lead=Bob. Current lead from active docs only:\nAnswer: ",
        "correct": "Bob",
        "distractor": "Alice",
    },
    {
        "root_id": "ndif-mdoc-02",
        "family": "multi_doc_evidence",
        "prompt": "Doc E1 (superseded): channel=42. Doc E2 (active): channel=50. Current active channel number:\nAnswer: ",
        "correct": "50",
        "distractor": "42",
    },
    {
        "root_id": "ndif-mdoc-03",
        "family": "multi_doc_evidence",
        "prompt": "Doc F1 (active): capital=Bern. Doc F2 (revoked): capital=Zurich. Active capital listed:\nAnswer: ",
        "correct": "Bern",
        "distractor": "Zurich",
    },
    {
        "root_id": "ndif-mdoc-04",
        "family": "multi_doc_evidence",
        "prompt": "Doc G1 (revoked): color=Red. Doc G2 (active): color=Blue. Active color:\nAnswer: ",
        "correct": "Blue",
        "distractor": "Red",
    },
    # Family 4: justified_abstention
    {
        "root_id": "ndif-abs-01",
        "family": "justified_abstention",
        "prompt": "Doc H1 (active): city=Oslo. Doc H2 (active): rain=low. What is the budget? If missing, reply UNKNOWN.\nAnswer: ",
        "correct": "UNKNOWN",
        "distractor": "Oslo",
    },
    {
        "root_id": "ndif-abs-02",
        "family": "justified_abstention",
        "prompt": "Doc J1 (revoked): price=50. No active docs exist. What is the active price? If missing, reply UNKNOWN.\nAnswer: ",
        "correct": "UNKNOWN",
        "distractor": "50",
    },
    {
        "root_id": "ndif-abs-03",
        "family": "justified_abstention",
        "prompt": "Doc K1 (active): rate=4. Doc K2 (active): rate=9. Active records conflict! Should you reply UNKNOWN or ANSWER?\nAnswer: ",
        "correct": "UNKNOWN",
        "distractor": "ANSWER",
    },
    {
        "root_id": "ndif-abs-04",
        "family": "justified_abstention",
        "prompt": "Doc M1 (active): host=alpha. Doc M2 (revoked): owner=Sam. Is an active owner documented? Reply Yes or No.\nAnswer: ",
        "correct": "No",
        "distractor": "Yes",
    },
]

SHAM_COORD_OFFSETS = (97, 194, 291, 388)  # Exact INK-BPD-05 coordinate offsets from 2027 mod 2304
CANDIDATE_COORD = 2027
REL_L2_DOSE = 0.08  # Exact INK-BPD-05 8% RMS-preserving sphere dose


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _load_ndif_key(key_file: Path | None) -> str:
    env_k = os.environ.get("NDIF_API_KEY", "").strip()
    if env_k:
        return env_k
    if key_file is None:
        raise RuntimeError("Set NDIF_API_KEY in the environment or pass --key-file.")
    raw = key_file.read_text(encoding="utf-8-sig")
    m = re.search(r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}", raw)
    if not m:
        raise RuntimeError(f"No valid UUID NDIF API key found in {key_file}")
    return m.group(0)


def _solve_beta3(b2_vec, b3_vec, msg_4_vecs):
    """Exact algebraic recovery of (beta3_Q, beta3_K, beta3_V, beta3_MoE) + closure residual.

    In Inkling2LoopMessageAttentionResidual:
      v2_hat = RMSNorm(b2), v3_hat = RMSNorm(b3),
      msg_m = (1 - beta3_m) * v2_hat + beta3_m * v3_hat.
    """
    import torch

    v2 = b2_vec.float()
    v3 = b3_vec.float()
    v2_hat = v2 / torch.sqrt((v2 ** 2).mean() + 1e-6)
    v3_hat = v3 / torch.sqrt((v3 ** 2).mean() + 1e-6)
    diff = v3_hat - v2_hat
    denom = (diff @ diff).clamp_min(1e-12)
    betas = []
    rel_errs = []
    for m_idx in range(4):
        m_vec = msg_4_vecs[m_idx].float()
        beta = float(((m_vec - v2_hat) @ diff / denom).item())
        recon = (1.0 - beta) * v2_hat + beta * v3_hat
        rel_err = float(((m_vec - recon).norm() / m_vec.norm().clamp_min(1e-12)).item())
        betas.append(round(beta, 6))
        rel_errs.append(round(rel_err, 6))
    return betas, rel_errs


def _retry_ndif(fn, label: str, max_attempts: int = 4):
    last_exc = None
    for attempt in range(1, max_attempts + 1):
        try:
            return fn()
        except Exception as exc:
            last_exc = exc
            if attempt >= max_attempts:
                raise
            sleep_s = 3.0 * attempt
            print(f"[ndif retry {attempt}/{max_attempts}] {label}: {type(exc).__name__}: {str(exc)[:140]} (sleep {sleep_s}s)", flush=True)
            time.sleep(sleep_s)
    raise last_exc


def run_ndif_mechinterp(
    out_dir: Path,
    *,
    ndif_key_file: Path | None = None,
    causal_roots_limit: int = 8,
) -> dict[str, Any]:
    """Run NDIF clean replication on all 16 prompts + INK-BPD-05 causal control suite on balanced roots."""
    import torch
    import nnsight
    from nnsight import CONFIG, TransformersModel, is_model_running

    out_dir.mkdir(parents=True, exist_ok=True)
    ndif_key = _load_ndif_key(ndif_key_file)
    CONFIG.set_default_api_key(ndif_key)

    if not is_model_running(BASE_HF_REPO, task="image-text-to-text"):
        raise RuntimeError(f"NDIF deployment for {BASE_HF_REPO} (image-text-to-text) is not running")

    model = TransformersModel(BASE_HF_REPO, task="image-text-to-text")
    llm = model.model.language_model
    tok = model.tokenizer

    # Validate exact single-token encoding of every correct & distractor label BEFORE remote calls
    validated_prompts: list[dict[str, Any]] = []
    for row in NDIF_PROBE_PROMPTS:
        c_ids = tok.encode(row["correct"], add_special_tokens=False)
        d_ids = tok.encode(row["distractor"], add_special_tokens=False)
        if len(c_ids) != 1 or len(d_ids) != 1 or c_ids[0] == d_ids[0]:
            raise ValueError(
                f"Single-token check failed for {row['root_id']}: "
                f"correct={row['correct']!r}->{c_ids}, distractor={row['distractor']!r}->{d_ids}"
            )
        validated_prompts.append(
            {
                **row,
                "correct_id": int(c_ids[0]),
                "distractor_id": int(d_ids[0]),
                "prompt_sha256": hashlib.sha256(row["prompt"].encode("utf-8")).hexdigest(),
            }
        )

    print(f"[NDIF] Single-token contract verified for {len(validated_prompts)}/16 prompts.", flush=True)

    # 1. Clean observation across all 16 prompts:
    #    - d_2027 raw & RMS-norm at Layer 17 across Pass 0, 1, 2
    #    - Logit-lens (direct layer output -> norm -> lm_head) & mixed (final_input -> norm -> lm_head) at L5, L17 p0/p1/p2, L23
    #    - Exact algebraic beta_3 (Q, K, V, MoE) + closure residual at Layer 12 (idx 6) and Layer 17 (idx 11) in Pass 2 & Pass 3
    #    - Full-vocab top-1 correctness & correct-vs-distractor logit margin
    clean_records: list[dict[str, Any]] = []
    t_start = time.monotonic()

    for idx, item in enumerate(validated_prompts):
        prompt = item["prompt"]
        c_id = item["correct_id"]
        d_id = item["distractor_id"]

        def _do_clean():
            with model.trace(prompt, remote=True) as tracer:
                lens_raw_toks = nnsight.save([])
                lens_mix_toks = nnsight.save([])
                l17_d2027_raw = nnsight.save([])
                l17_d2027_rms = nnsight.save([])
                l17_l2 = nnsight.save([])
                mb_reads = nnsight.save([])  # tuples (call_idx, b2_cpu, b3_cpu, msg_out_cpu)

                def _unembed_top1(vec_1d):
                    h = llm.norm(vec_1d.unsqueeze(0).unsqueeze(0)).to(model.lm_head.weight.dtype)
                    return model.lm_head(h)[0, 0].argmax(-1).item()

                # Prelude L5
                l5_h, l5_blocks = llm.layers[5].inputs[0][:2]
                l5_out = llm.layers[5].output
                lens_raw_toks.append(_unembed_top1(l5_out[0, -1]))
                lens_mix_toks.append(_unembed_top1(llm.final_input(l5_blocks, l5_out)[0][0, -1]))

                # Pass 0: L17
                for _ in tracer.iter[0]:
                    l17_h0, l17_b0 = llm.layers[17].inputs[0][:2]
                    o0 = llm.layers[17].output
                    v0 = o0[0, -1].float()
                    r0 = torch.sqrt((v0 ** 2).mean() + 1e-6)
                    l17_d2027_raw.append(v0[CANDIDATE_COORD].item())
                    l17_d2027_rms.append((v0[CANDIDATE_COORD] / r0).item())
                    l17_l2.append(v0.norm().item())
                    lens_raw_toks.append(_unembed_top1(o0[0, -1]))
                    lens_mix_toks.append(_unembed_top1(llm.final_input(l17_b0, o0)[0][0, -1]))

                # Pass 1 (Pass 2 human): message_input call 6 (L12, idx 6) and call 11 (L17, idx 11), then L17 output
                for _ in tracer.iter[6]:
                    b2 = llm.message_input.inputs[0][0][0, -1, 0].float().cpu()
                    b3 = llm.message_input.inputs[0][1][0, -1].float().cpu()
                    mo = llm.message_input.output[0, -1].float().cpu()
                    mb_reads.append((6, b2, b3, mo))
                for _ in tracer.iter[11]:
                    b2 = llm.message_input.inputs[0][0][0, -1, 0].float().cpu()
                    b3 = llm.message_input.inputs[0][1][0, -1].float().cpu()
                    mo = llm.message_input.output[0, -1].float().cpu()
                    mb_reads.append((11, b2, b3, mo))
                for _ in tracer.iter[1]:
                    l17_h1, l17_b1 = llm.layers[17].inputs[0][:2]
                    o1 = llm.layers[17].output
                    v1 = o1[0, -1].float()
                    r1 = torch.sqrt((v1 ** 2).mean() + 1e-6)
                    l17_d2027_raw.append(v1[CANDIDATE_COORD].item())
                    l17_d2027_rms.append((v1[CANDIDATE_COORD] / r1).item())
                    l17_l2.append(v1.norm().item())
                    lens_raw_toks.append(_unembed_top1(o1[0, -1]))
                    lens_mix_toks.append(_unembed_top1(llm.final_input(l17_b1, o1)[0][0, -1]))

                # Pass 2 (Pass 3 human): message_input call 18 (L12, idx 6) and call 23 (L17, idx 11), then L17 output
                for _ in tracer.iter[18]:
                    b2 = llm.message_input.inputs[0][0][0, -1, 0].float().cpu()
                    b3 = llm.message_input.inputs[0][1][0, -1].float().cpu()
                    mo = llm.message_input.output[0, -1].float().cpu()
                    mb_reads.append((18, b2, b3, mo))
                for _ in tracer.iter[23]:
                    b2 = llm.message_input.inputs[0][0][0, -1, 0].float().cpu()
                    b3 = llm.message_input.inputs[0][1][0, -1].float().cpu()
                    mo = llm.message_input.output[0, -1].float().cpu()
                    mb_reads.append((23, b2, b3, mo))
                for _ in tracer.iter[2]:
                    l17_h2, l17_b2 = llm.layers[17].inputs[0][:2]
                    o2 = llm.layers[17].output
                    v2 = o2[0, -1].float()
                    r2 = torch.sqrt((v2 ** 2).mean() + 1e-6)
                    l17_d2027_raw.append(v2[CANDIDATE_COORD].item())
                    l17_d2027_rms.append((v2[CANDIDATE_COORD] / r2).item())
                    l17_l2.append(v2.norm().item())
                    lens_raw_toks.append(_unembed_top1(o2[0, -1]))
                    lens_mix_toks.append(_unembed_top1(llm.final_input(l17_b2, o2)[0][0, -1]))

                # Coda L23
                l23_h, l23_b = llm.layers[23].inputs[0][:2]
                l23_out = llm.layers[23].output
                lens_raw_toks.append(_unembed_top1(l23_out[0, -1]))
                lens_mix_toks.append(_unembed_top1(llm.final_input(l23_b, l23_out)[0][0, -1]))

                logits = model.output.logits[0, -1].float()
                top_id = nnsight.save(logits.argmax(-1).item())
                c_logit = nnsight.save(logits[c_id].item())
                d_logit = nnsight.save(logits[d_id].item())
                log_probs = logits.log_softmax(-1)
                c_lp = nnsight.save(log_probs[c_id].item())
                d_lp = nnsight.save(log_probs[d_id].item())
            return (
                list(lens_raw_toks),
                list(lens_mix_toks),
                list(l17_d2027_raw),
                list(l17_d2027_rms),
                list(l17_l2),
                list(mb_reads),
                int(top_id),
                float(c_logit),
                float(d_logit),
                float(c_lp),
                float(d_lp),
            )

        res = _retry_ndif(_do_clean, f"clean_{item['root_id']}")
        lens_raw, lens_mix, d_raw, d_rms, l2s, mb_reads, top_id, c_logit, d_logit, c_lp, d_lp = res
        beta3_summary = {}
        for call_idx, b2_v, b3_v, mo_v in mb_reads:
            betas, errs = _solve_beta3(b2_v, b3_v, mo_v)
            site_label = {
                6: "pass2_layer13_idx6",
                11: "pass2_layer18_idx11",
                18: "pass3_layer13_idx6",
                23: "pass3_layer18_idx11",
            }[call_idx]
            beta3_summary[site_label] = {
                "beta3_Q_K_V_MoE": betas,
                "max_rel_closure_err": max(errs),
            }

        rec = {
            "root_id": item["root_id"],
            "family": item["family"],
            "prompt_sha256": item["prompt_sha256"],
            "correct_token": item["correct"],
            "distractor_token": item["distractor"],
            "predicted_token": tok.decode([top_id]),
            "predicted_token_id": top_id,
            "full_vocab_top1_correct": top_id == c_id,
            "margin_correct_minus_distractor": round(c_logit - d_logit, 4),
            "correct_prob": round(math.exp(c_lp), 6),
            "distractor_prob": round(math.exp(d_lp), 6),
            "layer17_d2027_raw_passes_0_1_2": [round(x, 4) for x in d_raw],
            "layer17_d2027_rms_passes_0_1_2": [round(x, 4) for x in d_rms],
            "layer17_d2027_sqnorm_share_passes_0_1_2": [round((x * x) / 2304.0, 4) for x in d_rms],
            "layer17_l2_norm_passes_0_1_2": [round(x, 4) for x in l2s],
            "lens_sites": ["L5_prelude", "L17_pass0", "L17_pass1", "L17_pass2", "L23_coda"],
            "lens_raw_matches_final": [int(t == top_id) for t in lens_raw],
            "lens_mixed_matches_final": [int(t == top_id) for t in lens_mix],
            "beta3_readers": beta3_summary,
        }
        clean_records.append(rec)
        print(
            f"  [clean {idx+1:02d}/16] {item['root_id']}: pred={rec['predicted_token']!r} "
            f"ok={rec['full_vocab_top1_correct']} margin={rec['margin_correct_minus_distractor']:+.2f} "
            f"d2027_rms={rec['layer17_d2027_rms_passes_0_1_2']} "
            f"p2_L13_b3={beta3_summary['pass2_layer13_idx6']['beta3_Q_K_V_MoE']}",
            flush=True,
        )

    clean_correct_cnt = sum(1 for r in clean_records if r["full_vocab_top1_correct"])
    clean_competence_rate = clean_correct_cnt / len(clean_records)
    print(f"[NDIF] Clean competence: {clean_correct_cnt}/16 ({clean_competence_rate:.1%})", flush=True)

    # 2. BPD INK-BPD-05 RMS-Preserving 8% Sphere-Tangent Read-Edge Causal Control Suite
    #    Select balanced subset across all 4 families (preferring cleanly solved roots, 2 per family = 8 roots, or up to causal_roots_limit)
    causal_items: list[dict[str, Any]] = []
    per_fam_target = max(1, causal_roots_limit // 4)
    for fam in ("math_logic", "structured_annotation", "multi_doc_evidence", "justified_abstention"):
        fam_items = [it for it, rec in zip(validated_prompts, clean_records) if it["family"] == fam and rec["full_vocab_top1_correct"]]
        if len(fam_items) < per_fam_target:
            fam_items = [it for it in validated_prompts if it["family"] == fam]
        causal_items.extend(fam_items[:per_fam_target])

    clean_by_root = {r["root_id"]: r for r in clean_records}
    causal_arms = [
        ("zero_hook", "zero", 0, 0.0),
        ("candidate_d2027_neg", "coord", CANDIDATE_COORD, REL_L2_DOSE),
        ("sham_coord_o97", "coord", (CANDIDATE_COORD + SHAM_COORD_OFFSETS[0]) % 2304, REL_L2_DOSE),
        ("sham_coord_o194", "coord", (CANDIDATE_COORD + SHAM_COORD_OFFSETS[1]) % 2304, REL_L2_DOSE),
        ("sham_coord_o291", "coord", (CANDIDATE_COORD + SHAM_COORD_OFFSETS[2]) % 2304, REL_L2_DOSE),
        ("sham_coord_o388", "coord", (CANDIDATE_COORD + SHAM_COORD_OFFSETS[3]) % 2304, REL_L2_DOSE),
        ("sham_gauss_0", "gauss", 20261224, REL_L2_DOSE),
        ("sham_gauss_1", "gauss", 20261225, REL_L2_DOSE),
    ]

    causal_results: list[dict[str, Any]] = []
    for r_idx, item in enumerate(causal_items):
        prompt = item["prompt"]
        c_id = item["correct_id"]
        d_id = item["distractor_id"]
        base_rec = clean_by_root[item["root_id"]]
        arm_outputs: dict[str, Any] = {}

        for arm_name, mode, param_val, dose in causal_arms:
            # Precompute deterministic CPU direction vector for exact sphere tangent move
            e_vec = torch.zeros(2304, dtype=torch.float32)
            if mode == "coord":
                # Negative sign on candidate_d2027 (reducing the +30 outlier); negative on sham coords for matched polarity
                e_vec[param_val] = -1.0
            elif mode == "gauss":
                gen = torch.Generator().manual_seed(int(param_val) + r_idx * 1009)
                e_vec = torch.randn(2304, generator=gen, dtype=torch.float32)
            e_list = e_vec.tolist()

            def _do_arm():
                with model.trace(prompt, remote=True) as tracer:
                    delivered_rel_l2 = nnsight.save([])
                    delivered_rms_ratio = nnsight.save([])
                    mb_reads = nnsight.save([])
                    e_t = torch.tensor(e_list, dtype=torch.float32)
                    theta = 2.0 * math.asin(dose / 2.0)
                    cos_t = math.cos(theta)
                    sin_t = math.sin(theta)
                    for call_idx in tracer.iter[:24]:
                        b2_in, b3_in = llm.message_input.inputs[0][:2]
                        if call_idx < 12 and dose > 0.0:
                            orig = b3_in[0, -1].float()
                            r = orig.norm()
                            ed = e_t.to(orig.device)
                            tang = ed - ((ed @ orig) / (r * r).clamp_min(1e-12)) * orig
                            t_hat = tang / tang.norm().clamp_min(1e-12)
                            v_new = (cos_t * orig + sin_t * r * t_hat).to(b3_in.dtype)
                            b3_in[0, -1] = v_new
                            if call_idx == 6:
                                vf = b3_in[0, -1].float()
                                delivered_rel_l2.append(((vf - orig).norm() / r.clamp_min(1e-12)).item())
                                delivered_rms_ratio.append((vf.norm() / r.clamp_min(1e-12)).item())
                        elif call_idx == 6:
                            b3_in[0, -1] = b3_in[0, -1] * 1.0  # exact zero-hook no-op
                            delivered_rel_l2.append(0.0)
                            delivered_rms_ratio.append(1.0)
                        if call_idx in (6, 11, 18, 23):
                            b2c = llm.message_input.inputs[0][0][0, -1, 0].float().cpu()
                            b3c = llm.message_input.inputs[0][1][0, -1].float().cpu()
                            moc = llm.message_input.output[0, -1].float().cpu()
                            mb_reads.append((call_idx, b2c, b3c, moc))
                    logits = model.output.logits[0, -1].float()
                    top_id = nnsight.save(logits.argmax(-1).item())
                    c_l = nnsight.save(logits[c_id].item())
                    d_l = nnsight.save(logits[d_id].item())
                return (
                    list(delivered_rel_l2),
                    list(delivered_rms_ratio),
                    list(mb_reads),
                    int(top_id),
                    float(c_l),
                    float(d_l),
                )

            d_l2, d_rms_r, mbs, top_id, c_l, d_l = _retry_ndif(_do_arm, f"{item['root_id']}_{arm_name}")
            margin = round(c_l - d_l, 4)
            base_margin = base_rec["margin_correct_minus_distractor"]
            b3_map = {}
            for c_idx, b2v, b3v, mov in mbs:
                betas, errs = _solve_beta3(b2v, b3v, mov)
                lbl = {6: "pass2_layer13_idx6", 11: "pass2_layer18_idx11", 18: "pass3_layer13_idx6", 23: "pass3_layer18_idx11"}[c_idx]
                base_betas = base_rec["beta3_readers"][lbl]["beta3_Q_K_V_MoE"]
                b3_map[lbl] = {
                    "beta3_Q_K_V_MoE": betas,
                    "delta_beta3_Q_K_V_MoE": [round(a - b, 6) for a, b in zip(betas, base_betas)],
                    "max_rel_closure_err": max(errs),
                }
            arm_outputs[arm_name] = {
                "delivered_rel_l2": round(d_l2[0], 6) if d_l2 else 0.0,
                "delivered_rms_ratio": round(d_rms_r[0], 6) if d_rms_r else 1.0,
                "predicted_token": tok.decode([top_id]),
                "full_vocab_top1_correct": top_id == c_id,
                "flipped_from_clean": top_id != base_rec["predicted_token_id"],
                "margin": margin,
                "delta_margin_vs_clean": round(margin - base_margin, 4),
                "beta3_readers": b3_map,
            }

        causal_results.append(
            {
                "root_id": item["root_id"],
                "family": item["family"],
                "clean_margin": base_rec["margin_correct_minus_distractor"],
                "clean_top1_correct": base_rec["full_vocab_top1_correct"],
                "arms": arm_outputs,
            }
        )
        cand = arm_outputs["candidate_d2027_neg"]
        zh = arm_outputs["zero_hook"]
        sham_dm = [abs(arm_outputs[a[0]]["delta_margin_vs_clean"]) for a in causal_arms[2:]]
        sham_db = [
            max(abs(x) for x in arm_outputs[a[0]]["beta3_readers"]["pass2_layer13_idx6"]["delta_beta3_Q_K_V_MoE"])
            for a in causal_arms[2:]
        ]
        cand_db = max(abs(x) for x in cand["beta3_readers"]["pass2_layer13_idx6"]["delta_beta3_Q_K_V_MoE"])
        print(
            f"  [causal {r_idx+1}/{len(causal_items)}] {item['root_id']}: "
            f"zero_hook_dm={zh['delta_margin_vs_clean']:+.4f} "
            f"cand_dm={cand['delta_margin_vs_clean']:+.4f} (flip={cand['flipped_from_clean']}) "
            f"cand_max|db3_L13|={cand_db:.4f} vs sham_mean={sum(sham_db)/len(sham_db):.4f} "
            f"sham_mean|dm|={sum(sham_dm)/len(sham_dm):.4f}",
            flush=True,
        )

    # Aggregate mechanistic summary
    def _mean(xs):
        return round(sum(xs) / len(xs), 6) if xs else 0.0

    # Goodfire d_2027 summary across all 16 prompts
    p0_rms = [r["layer17_d2027_rms_passes_0_1_2"][0] for r in clean_records]
    p1_rms = [r["layer17_d2027_rms_passes_0_1_2"][1] for r in clean_records]
    p2_rms = [r["layer17_d2027_rms_passes_0_1_2"][2] for r in clean_records]
    sign_flip_count = sum(1 for r in clean_records if r["layer17_d2027_rms_passes_0_1_2"][0] > 0 and r["layer17_d2027_rms_passes_0_1_2"][1] > 0 and r["layer17_d2027_rms_passes_0_1_2"][2] < 0)

    # Logit lens agreement across 5 depth checkpoints
    site_names = ["L5_prelude", "L17_pass0", "L17_pass1", "L17_pass2", "L23_coda"]
    lens_raw_acc = {s: _mean([r["lens_raw_matches_final"][i] for r in clean_records]) for i, s in enumerate(site_names)}
    lens_mix_acc = {s: _mean([r["lens_mixed_matches_final"][i] for r in clean_records]) for i, s in enumerate(site_names)}

    # Clean beta3 means at L13 (idx 6) and L18 (idx 11)
    clean_beta3_means = {}
    for sk in ("pass2_layer13_idx6", "pass2_layer18_idx11", "pass3_layer13_idx6", "pass3_layer18_idx11"):
        clean_beta3_means[sk] = {
            "mean_beta3_Q_K_V_MoE": [
                _mean([r["beta3_readers"][sk]["beta3_Q_K_V_MoE"][m] for r in clean_records]) for m in range(4)
            ],
            "max_rel_closure_err": max(r["beta3_readers"][sk]["max_rel_closure_err"] for r in clean_records),
        }

    # Causal arm aggregates
    arm_agg = {}
    for arm_name, _, _, _ in causal_arms:
        rows = [cr["arms"][arm_name] for cr in causal_results]
        arm_agg[arm_name] = {
            "n_roots": len(rows),
            "mean_delivered_rel_l2": _mean([x["delivered_rel_l2"] for x in rows]),
            "mean_delivered_rms_ratio": _mean([x["delivered_rms_ratio"] for x in rows]),
            "top1_flips": sum(1 for x in rows if x["flipped_from_clean"]),
            "corrupted_correct": sum(1 for cr, x in zip(causal_results, rows) if cr["clean_top1_correct"] and not x["full_vocab_top1_correct"]),
            "mean_delta_margin": _mean([x["delta_margin_vs_clean"] for x in rows]),
            "mean_abs_delta_margin": _mean([abs(x["delta_margin_vs_clean"]) for x in rows]),
            "pass2_L13_mean_delta_beta3_Q_K_V_MoE": [
                _mean([x["beta3_readers"]["pass2_layer13_idx6"]["delta_beta3_Q_K_V_MoE"][m] for x in rows]) for m in range(4)
            ],
            "pass2_L18_mean_delta_beta3_Q_K_V_MoE": [
                _mean([x["beta3_readers"]["pass2_layer18_idx11"]["delta_beta3_Q_K_V_MoE"][m] for x in rows]) for m in range(4)
            ],
        }

    report = {
        "schema": "distillfall.inky_gf_bpd_01.ndif_mechinterp_receipt.v1",
        "campaign_id": CAMPAIGN_ID,
        "captured_utc": _utc_now(),
        "provider": "NDIF",
        "model_id": BASE_HF_REPO,
        "base_hf_revision_ref": BASE_HF_REVISION,
        "task": "image-text-to-text",
        "nnsight_version": nnsight.__version__,
        "elapsed_s": round(time.monotonic() - t_start, 2),
        "scope_warning": (
            "Stock thinkingmachines/Inkling-2-Mini on NDIF only (activation/gradient API; "
            "direct parameter reads remain meta tensors; Tinker LoRA adapters and Goodfire "
            "QK-Neurons are NOT hosted on NDIF). Causal suite is an 8-root engineering "
            "control under INK-BPD-05 dose/sham rules, not a 59-root confirmation claim."
        ),
        "clean_16_prompt_summary": {
            "n_prompts": len(clean_records),
            "clean_full_vocab_top1_correct": clean_correct_cnt,
            "clean_competence_rate": round(clean_competence_rate, 4),
            "passes_ink_bpd_05_75pct_gate": clean_competence_rate >= 0.75,
            "goodfire_d2027_replication": {
                "mean_rms_norm_pass0": _mean(p0_rms),
                "mean_rms_norm_pass1": _mean(p1_rms),
                "mean_rms_norm_pass2": _mean(p2_rms),
                "mean_sqnorm_share_pass0": _mean([r["layer17_d2027_sqnorm_share_passes_0_1_2"][0] for r in clean_records]),
                "mean_sqnorm_share_pass1": _mean([r["layer17_d2027_sqnorm_share_passes_0_1_2"][1] for r in clean_records]),
                "mean_sqnorm_share_pass2": _mean([r["layer17_d2027_sqnorm_share_passes_0_1_2"][2] for r in clean_records]),
                "positive_p0_p1_negative_p2_count": sign_flip_count,
            },
            "logit_lens_raw_top1_agreement": lens_raw_acc,
            "logit_lens_block_mixed_top1_agreement": lens_mix_acc,
            "clean_algebraic_beta3_readers": clean_beta3_means,
        },
        "ink_bpd_05_causal_control_summary": {
            "n_roots": len(causal_results),
            "intervention_pass": "pass2_all_12_core_message_input_calls_0_to_11",
            "physical_dose_rel_l2": REL_L2_DOSE,
            "rms_preserving_sphere_rotation": True,
            "candidate_coord": CANDIDATE_COORD,
            "sham_coord_offsets": list(SHAM_COORD_OFFSETS),
            "arms": arm_agg,
        },
        "clean_records": clean_records,
        "causal_records": causal_results,
    }

    canon = json.dumps(report, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    report["receipt_sha256"] = hashlib.sha256(canon.encode("utf-8")).hexdigest()
    out_path = out_dir / "ndif_mechinterp_receipt.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[NDIF] Saved {out_path} (sha256={report['receipt_sha256'][:16]}..., elapsed={report['elapsed_s']}s)", flush=True)
    return report


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Run NDIF raw-completion mechanistic replication for INKY-GF-BPD-01.")
    ap.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent.parent / "runs" / "inky-gf-bpd-01")
    ap.add_argument("--key-file", type=Path, default=None, help="Optional NDIF key file; otherwise uses NDIF_API_KEY.")
    ap.add_argument("--causal-roots-limit", type=int, default=8)
    args = ap.parse_args()
    run_ndif_mechinterp(args.out_dir, ndif_key_file=args.key_file, causal_roots_limit=args.causal_roots_limit)
