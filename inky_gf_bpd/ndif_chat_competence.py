"""Chat-templated NDIF INK-BPD-05 competence & causal verification on stock Inkling-2-Mini.

Raw-text completion on post-trained Inkling-2-Mini fails the INK-BPD-05 75% clean
full-vocab top-1 competence gate due to chat-format mismatch (emojis/digits).
This companion trace renders the exact same 16 prompts through Inkling-2-Mini's
pinned chat_template.jinja (reasoning_effort=0.0, assistant prefill 'Answer: ') to
test clean competence, d_2027 cross-loop surge/cleanup, algebraic beta_3 saturation,
and 8% RMS-preserving sphere-tangent read-edge causal controls under valid chat formatting.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

from . import BASE_HF_REPO, BASE_HF_REVISION, CAMPAIGN_ID
from .ndif_mechinterp import (
    CANDIDATE_COORD,
    NDIF_PROBE_PROMPTS,
    REL_L2_DOSE,
    SHAM_COORD_OFFSETS,
    _load_ndif_key,
    _retry_ndif,
    _solve_beta3,
)


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def run_chat_templated_ndif_probe(
    out_dir: Path,
    *,
    ndif_key_file: Path | None = None,
    causal_roots_limit: int = 8,
) -> dict[str, Any]:
    import torch
    import nnsight
    from nnsight import CONFIG, TransformersModel, is_model_running

    out_dir.mkdir(parents=True, exist_ok=True)
    CONFIG.set_default_api_key(_load_ndif_key(ndif_key_file))
    if not is_model_running(BASE_HF_REPO, task="image-text-to-text"):
        raise RuntimeError(f"NDIF deployment for {BASE_HF_REPO} is not running")

    model = TransformersModel(BASE_HF_REPO, task="image-text-to-text")
    llm = model.model.language_model
    tok = model.tokenizer

    rendered: list[dict[str, Any]] = []
    for row in NDIF_PROBE_PROMPTS:
        c_ids = tok.encode(row["correct"], add_special_tokens=False)
        d_ids = tok.encode(row["distractor"], add_special_tokens=False)
        assert len(c_ids) == 1 and len(d_ids) == 1
        # Strip trailing 'Answer: ' from user prompt and place it inside the assistant turn as prefill
        user_q = row["prompt"].replace("\nAnswer: ", "").strip()
        msgs = [
            {"role": "system", "content": "Reply concisely with ONLY the single requested answer token after 'Answer: '."},
            {"role": "user", "content": user_q},
        ]
        chat_prefix = tok.apply_chat_template(
            msgs,
            tokenize=False,
            add_generation_prompt=True,
            reasoning_effort=0.0,
        )
        # Prefill the non-thinking text block header + 'Answer: ' so the very next token is the answer!
        chat_prompt = chat_prefix + "<|content_text|>Answer: "
        rendered.append({
            **row,
            "chat_prompt": chat_prompt,
            "chat_prompt_sha256": hashlib.sha256(chat_prompt.encode("utf-8")).hexdigest(),
            "correct_id": int(c_ids[0]),
            "distractor_id": int(d_ids[0]),
        })

    t_start = time.monotonic()
    clean_records: list[dict[str, Any]] = []
    for idx, item in enumerate(rendered):
        cp = item["chat_prompt"]
        c_id, d_id = item["correct_id"], item["distractor_id"]

        def _do_clean():
            with model.trace(cp, remote=True) as tracer:
                l17_rms = nnsight.save([])
                mb_reads = nnsight.save([])
                for _ in tracer.iter[0]:
                    o0 = llm.layers[17].output[0, -1].float()
                    l17_rms.append((o0[CANDIDATE_COORD] / torch.sqrt((o0 ** 2).mean() + 1e-6)).item())
                for _ in tracer.iter[6]:
                    mb_reads.append((
                        6,
                        llm.message_input.inputs[0][0][0, -1, 0].float().cpu(),
                        llm.message_input.inputs[0][1][0, -1].float().cpu(),
                        llm.message_input.output[0, -1].float().cpu(),
                    ))
                for _ in tracer.iter[1]:
                    o1 = llm.layers[17].output[0, -1].float()
                    l17_rms.append((o1[CANDIDATE_COORD] / torch.sqrt((o1 ** 2).mean() + 1e-6)).item())
                for _ in tracer.iter[18]:
                    mb_reads.append((
                        18,
                        llm.message_input.inputs[0][0][0, -1, 0].float().cpu(),
                        llm.message_input.inputs[0][1][0, -1].float().cpu(),
                        llm.message_input.output[0, -1].float().cpu(),
                    ))
                for _ in tracer.iter[2]:
                    o2 = llm.layers[17].output[0, -1].float()
                    l17_rms.append((o2[CANDIDATE_COORD] / torch.sqrt((o2 ** 2).mean() + 1e-6)).item())
                logits = model.output.logits[0, -1].float()
                top_id = nnsight.save(logits.argmax(-1).item())
                c_l = nnsight.save(logits[c_id].item())
                d_l = nnsight.save(logits[d_id].item())
            return list(l17_rms), list(mb_reads), int(top_id), float(c_l), float(d_l)

        d_rms, mb_reads, top_id, c_l, d_l = _retry_ndif(_do_clean, f"chat_clean_{item['root_id']}")
        b3_map = {}
        for c_idx, b2v, b3v, mov in mb_reads:
            betas, errs = _solve_beta3(b2v, b3v, mov)
            b3_map["pass2_layer13_idx6" if c_idx == 6 else "pass3_layer13_idx6"] = {
                "beta3_Q_K_V_MoE": betas,
                "max_rel_closure_err": max(errs),
            }
        rec = {
            "root_id": item["root_id"],
            "family": item["family"],
            "chat_prompt_sha256": item["chat_prompt_sha256"],
            "correct_token": item["correct"],
            "distractor_token": item["distractor"],
            "predicted_token": tok.decode([top_id]),
            "predicted_token_id": top_id,
            "full_vocab_top1_correct": top_id == c_id,
            "margin_correct_minus_distractor": round(c_l - d_l, 4),
            "layer17_d2027_rms_passes_0_1_2": [round(x, 4) for x in d_rms],
            "beta3_readers": b3_map,
        }
        clean_records.append(rec)
        print(
            f"  [chat clean {idx+1:02d}/16] {item['root_id']}: pred={rec['predicted_token']!r} "
            f"ok={rec['full_vocab_top1_correct']} margin={rec['margin_correct_minus_distractor']:+.2f} "
            f"d2027_rms={rec['layer17_d2027_rms_passes_0_1_2']}",
            flush=True,
        )

    clean_ok = sum(1 for r in clean_records if r["full_vocab_top1_correct"])
    print(f"[NDIF CHAT] Clean full-vocab top-1 competence: {clean_ok}/16 ({clean_ok/16:.1%})", flush=True)

    # Run causal suite on 8 balanced competent roots (zero_hook + candidate_d2027_neg + 4 coord shams + 2 gauss shams)
    causal_items: list[dict[str, Any]] = []
    per_fam = max(1, causal_roots_limit // 4)
    for fam in ("math_logic", "structured_annotation", "multi_doc_evidence", "justified_abstention"):
        f_ok = [it for it, rec in zip(rendered, clean_records) if it["family"] == fam and rec["full_vocab_top1_correct"]]
        if len(f_ok) < per_fam:
            f_ok = [it for it in rendered if it["family"] == fam]
        causal_items.extend(f_ok[:per_fam])

    clean_by_root = {r["root_id"]: r for r in clean_records}
    causal_arms = [
        ("unhooked_repeat", "unhooked", 0, 0.0),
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
        cp = item["chat_prompt"]
        c_id, d_id = item["correct_id"], item["distractor_id"]
        base_rec = clean_by_root[item["root_id"]]
        arm_outputs: dict[str, Any] = {}
        for arm_name, mode, param_val, dose in causal_arms:
            e_vec = torch.zeros(2304, dtype=torch.float32)
            if mode == "coord":
                e_vec[param_val] = -1.0
            elif mode == "gauss":
                gen = torch.Generator().manual_seed(int(param_val) + r_idx * 1009)
                e_vec = torch.randn(2304, generator=gen, dtype=torch.float32)
            e_list = e_vec.tolist()

            def _do_arm():
                with model.trace(cp, remote=True) as tracer:
                    delivered_rel_l2 = nnsight.save([])
                    delivered_rms_ratio = nnsight.save([])
                    mb_reads = nnsight.save([])
                    e_t = torch.tensor(e_list, dtype=torch.float32)
                    theta = 2.0 * math.asin(dose / 2.0)
                    cos_t, sin_t = math.cos(theta), math.sin(theta)
                    for call_idx in tracer.iter[:24]:
                        b2_in, b3_in = llm.message_input.inputs[0][:2]
                        if call_idx < 12 and dose > 0.0:
                            orig = b3_in[0, -1].float()
                            r = orig.norm()
                            ed = e_t.to(orig.device)
                            tang = ed - ((ed @ orig) / (r * r).clamp_min(1e-12)) * orig
                            t_hat = tang / tang.norm().clamp_min(1e-12)
                            b3_in[0, -1] = (cos_t * orig + sin_t * r * t_hat).to(b3_in.dtype)
                            if call_idx == 6:
                                vf = b3_in[0, -1].float()
                                delivered_rel_l2.append(((vf - orig).norm() / r.clamp_min(1e-12)).item())
                                delivered_rms_ratio.append((vf.norm() / r.clamp_min(1e-12)).item())
                        elif call_idx == 6:
                            if mode == "zero":
                                b3_in[0, -1] = b3_in[0, -1] * 1.0
                            delivered_rel_l2.append(0.0)
                            delivered_rms_ratio.append(1.0)
                        if call_idx == 6:
                            mb_reads.append((
                                6,
                                llm.message_input.inputs[0][0][0, -1, 0].float().cpu(),
                                llm.message_input.inputs[0][1][0, -1].float().cpu(),
                                llm.message_input.output[0, -1].float().cpu(),
                            ))
                    logits = model.output.logits[0, -1].float()
                    top_id = nnsight.save(logits.argmax(-1).item())
                    c_l = nnsight.save(logits[c_id].item())
                    d_l = nnsight.save(logits[d_id].item())
                return list(delivered_rel_l2), list(delivered_rms_ratio), list(mb_reads), int(top_id), float(c_l), float(d_l)

            d_l2, d_rms_r, mbs, top_id, c_l, d_l = _retry_ndif(_do_arm, f"chat_{item['root_id']}_{arm_name}")
            margin = round(c_l - d_l, 4)
            base_m = base_rec["margin_correct_minus_distractor"]
            betas, errs = _solve_beta3(mbs[0][1], mbs[0][2], mbs[0][3])
            base_b = base_rec["beta3_readers"]["pass2_layer13_idx6"]["beta3_Q_K_V_MoE"]
            arm_outputs[arm_name] = {
                "delivered_rel_l2": round(d_l2[0], 6) if d_l2 else 0.0,
                "delivered_rms_ratio": round(d_rms_r[0], 6) if d_rms_r else 1.0,
                "predicted_token": tok.decode([top_id]),
                "full_vocab_top1_correct": top_id == c_id,
                "flipped_from_clean": top_id != base_rec["predicted_token_id"],
                "margin": margin,
                "delta_margin_vs_clean": round(margin - base_m, 4),
                "pass2_L13_beta3": betas,
                "pass2_L13_delta_beta3": [round(a - b, 6) for a, b in zip(betas, base_b)],
            }
        causal_results.append({
            "root_id": item["root_id"],
            "family": item["family"],
            "clean_top1_correct": base_rec["full_vocab_top1_correct"],
            "clean_margin": base_rec["margin_correct_minus_distractor"],
            "arms": arm_outputs,
        })
        cand = arm_outputs["candidate_d2027_neg"]
        sham_dm = [abs(arm_outputs[a[0]]["delta_margin_vs_clean"]) for a in causal_arms[3:]]
        print(
            f"  [chat causal {r_idx+1}/{len(causal_items)}] {item['root_id']}: "
            f"unhook_rep_dm={arm_outputs['unhooked_repeat']['delta_margin_vs_clean']:+.4f} "
            f"zh_dm={arm_outputs['zero_hook']['delta_margin_vs_clean']:+.4f} "
            f"cand_dm={cand['delta_margin_vs_clean']:+.4f} (flip={cand['flipped_from_clean']}) "
            f"sham_mean|dm|={sum(sham_dm)/len(sham_dm):.4f}",
            flush=True,
        )

    def _mean(xs):
        return round(sum(xs) / len(xs), 6) if xs else 0.0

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
            "pass2_L13_mean_delta_beta3": [
                _mean([x["pass2_L13_delta_beta3"][m] for x in rows]) for m in range(4)
            ],
        }

    report = {
        "schema": "distillfall.inky_gf_bpd_01.ndif_chat_mechinterp_receipt.v1",
        "campaign_id": CAMPAIGN_ID,
        "captured_utc": _utc_now(),
        "provider": "NDIF",
        "model_id": BASE_HF_REPO,
        "rendering": "chat_template_jinja_reasoning_effort_0_with_content_text_prefill",
        "elapsed_s": round(time.monotonic() - t_start, 2),
        "clean_16_prompt_summary": {
            "n_prompts": len(clean_records),
            "clean_full_vocab_top1_correct": clean_ok,
            "clean_competence_rate": round(clean_ok / len(clean_records), 4),
            "passes_ink_bpd_05_75pct_gate": (clean_ok / len(clean_records)) >= 0.75,
            "d2027_mean_rms_passes_0_1_2": [
                _mean([r["layer17_d2027_rms_passes_0_1_2"][p] for r in clean_records]) for p in range(3)
            ],
            "d2027_pos_p0_p1_neg_p2_count": sum(
                1 for r in clean_records
                if r["layer17_d2027_rms_passes_0_1_2"][0] > 0
                and r["layer17_d2027_rms_passes_0_1_2"][1] > 0
                and r["layer17_d2027_rms_passes_0_1_2"][2] < 0
            ),
            "pass2_L13_mean_beta3_Q_K_V_MoE": [
                _mean([r["beta3_readers"]["pass2_layer13_idx6"]["beta3_Q_K_V_MoE"][m] for r in clean_records])
                for m in range(4)
            ],
        },
        "ink_bpd_05_causal_control_summary": {
            "n_roots": len(causal_results),
            "physical_dose_rel_l2": REL_L2_DOSE,
            "rms_preserving_sphere_rotation": True,
            "arms": arm_agg,
        },
        "clean_records": clean_records,
        "causal_records": causal_results,
    }
    report["receipt_sha256"] = hashlib.sha256(
        json.dumps(report, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    out_path = out_dir / "ndif_chat_mechinterp_receipt.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[NDIF CHAT] Saved {out_path} (elapsed={report['elapsed_s']}s)", flush=True)
    return report


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Run NDIF chat-templated mechanistic probe for INKY-GF-BPD-01.")
    ap.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent.parent / "runs" / "inky-gf-bpd-01")
    ap.add_argument("--key-file", type=Path, default=None, help="Optional NDIF key file; otherwise uses NDIF_API_KEY.")
    ap.add_argument("--causal-roots-limit", type=int, default=8)
    args = ap.parse_args()
    run_chat_templated_ndif_probe(args.out_dir, ndif_key_file=args.key_file, causal_roots_limit=args.causal_roots_limit)
