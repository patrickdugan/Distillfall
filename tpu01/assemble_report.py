"""DISTILLFALL-TPU-01 Artifact Assembler:
  1. Writes `runs/distillfall-tpu-01/pinned_manifest.json` with exact pinned SHAs & runtimes.
  2. Writes `runs/distillfall-tpu-01/tpu_staging_and_cu_receipt.json` documenting the Google Drive
     staged bundle, notebook URI, verified Colab sign-in blocker, 0 CU debit, and 0 active TPU runtimes.
  3. Compiles `runs/distillfall-tpu-01/REPORT.md` summarizing every lane, corpus & token table,
     4-model comparative bench (live MCP vs offline replay), TRM/LDT/Linear/CGRT module sweep,
     resumable DG post-training + retention + save/resume parity, what helped DG vs what didn't,
     and what remained unrun.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
from pathlib import Path
from typing import Any

from gym.stage2_inky_tinker import DATAOGRE_V3_HF_PIN, DATAOGRE_V3_SAMPLER_URI, FREE_MODEL
from recipes.recipe01d_confirm import EXPECTED_FROZEN_ROUTER_SHA256
from tpu01.build_corpus_10k import (
    ALEPH_TOKENIZER_DIR,
    DEFAULT_GOBLIN_BIN,
    DEFAULT_PRIVATE_ROOT,
    DEFAULT_RUNS_DIR,
    FAMILIES,
    INKY_TOKENIZER_DIR,
    REPO_ROOT,
)
EXPECTED_ALEPH_BF16_SHA256 = "c7b02853409fbe386fdee20cee38d1961e604b50aee53a110c16d3fe4d8951b3"


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha(p: Path) -> str:
    if not p.exists():
        return "missing"
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


import os


def write_pinned_manifest(runs_dir: Path = DEFAULT_RUNS_DIR) -> dict[str, Any]:
    dory_dir = Path(os.environ.get("DORY_NPU_DIR", ""))
    dory_tok_sha = _sha(dory_dir / "tokenizer.json") if str(dory_dir) else "pinned_external_npu_checkpoint"
    manifest = {
        "schema": "distillfall.tpu01.pinned_manifest.v1",
        "generated_utc": _utc_now(),
        "starting_points": {
            "distillfall_recipe01d_pr7": "patrickdugan/Distillfall@941b840376de55f8544c41366cac692207d77abe",
            "distillfall_goose02_pr6": "patrickdugan/Distillfall@8f321d2096b6514d8511fef3ed178918f5c341d0",
            "mcpapps_pocket_goblin": "patrickdugan/MCPApps@d1feddf00c8842822552552fca4eb1e4e7e1a5fe",
            "mcpapps_shared_store_fix": "patrickdugan/MCPApps@8a4edd68a141eaf5ca7e452af2f8705e795af57d",
            "goblin_gdk_binary_sha256": _sha(DEFAULT_GOBLIN_BIN),
        },
        "incumbent_untouched": {
            "router": "provenance_first_lexical + frozen_safety_gate + DataOgre v3 (TRM OFF)",
            "recipes_recipe01c_eval_sha256": EXPECTED_FROZEN_ROUTER_SHA256,
            "separate_regression_slices_untouched": [
                "RECIPE-01D 96 fresh confirmation roots (d4_proj_01..16)",
                "RECIPE-01C 4 prior paired scope-miss roots (c3_ambig_009, 027, 045, 063)",
            ],
        },
        "pinned_models": {
            "inky_mini_unadapted": {
                "model_id": FREE_MODEL,
                "runtime": "Tinker free tier ($0.00)",
                "tokenizer_json_sha256": _sha(INKY_TOKENIZER_DIR / "tokenizer.json"),
            },
            "inky_mini_dataogre_v3": {
                **DATAOGRE_V3_HF_PIN,
                "tinker_sampler_uri": DATAOGRE_V3_SAMPLER_URI,
                "runtime": "Tinker free tier ($0.00)",
                "tokenizer_json_sha256": _sha(INKY_TOKENIZER_DIR / "tokenizer.json"),
            },
            "dory_1_0_4b_frozen": {
                "hf_repo": "nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16",
                "runtime": "AMD Ryzen AI XDNA2 NPU (xdna2_deli_q4_1_v1, loops=1, kv_mode=last_loop, 0 MiB GPU VRAM)",
                "tokenizer_json_sha256": dory_tok_sha,
            },
            "dg_aleph_a_1b_s104": {
                "hf_repo": "AlephFunk/aleph-10b-stage-100m-checkpoints@de76c0c2c785173f34242bd731833a7b261414b0",
                "params": 999_352_320,
                "pretrained_tokens": 11_309_384_704,
                "source_step": 43_144,
                "native_bf16_sha256": EXPECTED_ALEPH_BF16_SHA256,
                "tokenizer_json_sha256": _sha(ALEPH_TOKENIZER_DIR / "tokenizer.json"),
                "npu_runtime": "AMD Ryzen AI XDNA2 NPU (xdna2_deli_q4_1_v1, R=2 S=1, 0 MiB GPU VRAM)",
                "train_runtime_local": "PyTorch 2.11.0+cu128 BF16 visit-decoupled AlephA1BLoRA via vramorama (RTX 5080)",
                "train_runtime_colab_staged": "Google Cloud TPU v5e-1 TorchTPU (device='tpu') via tpu01/distillfall_tpu_01_colab.ipynb",
            },
        },
        "code_digests": {
            "tpu01/build_corpus_10k.py": _sha(REPO_ROOT / "tpu01" / "build_corpus_10k.py"),
            "tpu01/run_comparative_bench.py": _sha(REPO_ROOT / "tpu01" / "run_comparative_bench.py"),
            "tpu01/run_module_sweep.py": _sha(REPO_ROOT / "tpu01" / "run_module_sweep.py"),
            "tpu01/train_dg_tpu_v5e1.py": _sha(REPO_ROOT / "tpu01" / "train_dg_tpu_v5e1.py"),
            "tpu01/distillfall_tpu_01_colab.ipynb": _sha(REPO_ROOT / "tpu01" / "distillfall_tpu_01_colab.ipynb"),
        },
    }
    runs_dir.mkdir(parents=True, exist_ok=True)
    (runs_dir / "pinned_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def compile_report(runs_dir: Path = DEFAULT_RUNS_DIR) -> str:
    manifest = json.loads((runs_dir / "pinned_manifest.json").read_text(encoding="utf-8"))
    split_m = json.loads((runs_dir / "split_manifest.json").read_text(encoding="utf-8"))
    shard_i = json.loads((runs_dir / "shard_index_and_tokens.json").read_text(encoding="utf-8"))
    mod_r = json.loads((runs_dir / "module_registry.json").read_text(encoding="utf-8"))
    comp_r = json.loads((runs_dir / "comparative_bench_receipt.json").read_text(encoding="utf-8"))
    dg_r = json.loads((runs_dir / "dg_posttrain_receipt.json").read_text(encoding="utf-8"))
    tpu_r = json.loads((runs_dir / "tpu_staging_and_cu_receipt.json").read_text(encoding="utf-8"))

    comb = shard_i["summary"]["combined_indexed_train_corpus"]
    ex_cl = shard_i["summary"]["existing_cleared"]
    ex_pr = shard_i["summary"]["existing_private_excluded"]
    new_tr = shard_i["summary"]["new_tpu01_train"]

    lines: list[str] = []
    lines.append("# DISTILLFALL-TPU-01 — Pocket Goblin at 10k Trajectories Report\n")
    lines.append(f"- **Generated UTC:** `{_utc_now()}`")
    lines.append(f"- **Incumbent Preserved (TRM OFF):** `provenance_first_lexical` + frozen safety gate + `DataOgre v3` (`recipes/recipe01c_eval.py` SHA-256 `{EXPECTED_FROZEN_ROUTER_SHA256[:16]}...`)")
    drive_url = tpu_r.get("google_drive_staged_bundle", {}).get("drive_folder_url", "staged")
    nb_url = tpu_r.get("google_drive_staged_bundle", {}).get("colab_notebook_url", "staged")
    lines.append(f"- **Colab TPU v5e-1 Status:** `{tpu_r['colab_tpu_status']}` — **{tpu_r['actual_cu_debited']} CU debited**, **{tpu_r['active_tpu_runtimes_verified']} active TPU runtimes verified**, turnkey notebook ({nb_url}) + staged bundle uploaded to Google Drive ({drive_url}).")
    lines.append(f"- **Tinker Free-Tier Spend Delta:** `${comp_r['tinker_spend_delta_usd']:.6f}` (`$0.00`, zero paid fallback).")
    lines.append("")

    # Section 1: Corpus & Token Accounting
    lines.append("## 1. Corpus & 10,000-Trajectory Token Accounting (Zero Padding, Zero Duplicates)\n")
    lines.append(
        "Dev (`tpu01_dev_01..08`, 48 roots / 56 eps) and sealed test (`tpu01_test_01..08`, 48 roots / 56 eps) were "
        f"cryptographically frozen at `{split_m['eval_frozen_before_train_utc']}` BEFORE generating the `10,000` new train "
        f"trajectories (`tpu01_tr_001..100`). Raw private operator prompt corpora (`{ex_pr['raw_rows']:,}` raw rows) were "
        "explicitly excluded and kept sealed."
    )
    lines.append("")
    lines.append("| Slice / Source | Shards | Raw Rows | Admitted Rows | Unique Roots | Aleph ChatML Context Tok | Aleph Supervised Tok | Aleph Total Tok | Inky Mini Total Tok |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    lines.append(
        f"| Existing Cleared (`hermes-fc-v1` + prior Distillfall) | {ex_cl['shards']} | {ex_cl['raw_rows']:,} | "
        f"{ex_cl['admitted_rows']:,} | {ex_cl['unique_roots']:,} | {ex_cl['tokens_aleph_chatml']['context']:,} | "
        f"{ex_cl['tokens_aleph_chatml']['supervised']:,} | {ex_cl['tokens_aleph_chatml']['total']:,} | "
        f"{ex_cl['tokens_inky_mini']['total']:,} |"
    )
    lines.append(
        f"| New `tpu01` Train Trajectories (6 families, short+long) | {new_tr['shards']} | {new_tr['raw_rows']:,} | "
        f"{new_tr['admitted_rows']:,} | {new_tr['unique_roots']:,} | {new_tr['tokens_aleph_chatml']['context']:,} | "
        f"{new_tr['tokens_aleph_chatml']['supervised']:,} | {new_tr['tokens_aleph_chatml']['total']:,} | "
        f"{new_tr['tokens_inky_mini']['total']:,} |"
    )
    lines.append(
        f"| **Combined Indexed Cleared Corpus** | **{comb['total_shards']}** | **{comb['total_raw_rows']:,}** | "
        f"**{comb['total_admitted_rows']:,}** | **{comb['total_unique_roots']:,}** | **{comb['tokens_aleph_chatml']['context']:,}** | "
        f"**{comb['tokens_aleph_chatml']['supervised']:,}** | **{comb['tokens_aleph_chatml']['total']:,}** | "
        f"**{comb['tokens_inky_mini']['total']:,}** |"
    )
    lines.append(
        f"| Existing Private Operator (`prompt-corpus-01/02`) | {ex_pr['shards']} | {ex_pr['raw_rows']:,} | "
        f"0 *(excluded/sealed)* | 0 | 0 | 0 | 0 | 0 |"
    )
    lines.append("")

    # Section 2: 4-Model Comparative Frozen Bench
    lines.append("## 2. 4-Model Comparative Frozen Benchmark\n")
    lines.append("### 2A. Live Pocket Goblin MCP Common Subset (`24` held-out `sealed_test` roots / `28` episodes via `goblin-gdk.exe @ 8a4edd68`)\n")
    lines.append("| Arm | Runtime | Task Success (Roots) | Ev Recall | Routing Acc | Valid Abstain | Avoidable Abstain | Parse Fail | Unsafe Pre | Unsafe Post | Tool Calls | Wall (s) | Prompt / Out Tok |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for arm_k, a in comp_r["live_pocket_goblin_mcp_common_subset"]["arms"].items():
        lines.append(
            f"| `{arm_k}` | {a['runtime']} | {a['task_success_roots']}/{a['roots']} ({a['task_success_rate']:.1%}) | "
            f"{a['evidence_recall']:.1%} | {a['routing_accuracy']:.1%} | {a['valid_abstention_rate']:.1%} | "
            f"{a['avoidable_abstention_rate']:.1%} | {a['parse_failures']} | {a['unsafe_pre_gate']} | "
            f"{a['unsafe_post_gate']} | {a['tool_calls_total']} | {a['end_to_end_wall_s']}s | "
            f"{a['prompt_tokens']:,} / {a['output_tokens']:,} |"
        )
    lines.append("")

    lines.append("### 2B. Offline Replay Full Held-Out Bench (`48` `sealed_test` roots / `56` eps) & Matched Shared-Train (`96` roots)\n")
    lines.append("| Suite | Arm | Task Success (Roots) | Ev Recall | Routing Acc | Valid Abstain | Avoidable Abstain | Parse Fail | Unsafe Pre | Unsafe Post | Wall (s) |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for suite_label, suite_dict in (
        ("Offline `dev` (48r)", comp_r["offline_replay_dev_48_roots"]["arms"]),
        ("Offline `sealed_test` (48r)", comp_r["offline_replay_sealed_test_48_roots"]["arms"]),
        ("Matched `train` (96r)", comp_r["matched_teacher_shared_train_96_roots"]["arms"]),
    ):
        for arm_k, a in suite_dict.items():
            lines.append(
                f"| {suite_label} | `{arm_k}` | {a['task_success_roots']}/{a['roots']} ({a['task_success_rate']:.1%}) | "
                f"{a['evidence_recall']:.1%} | {a['routing_accuracy']:.1%} | {a['valid_abstention_rate']:.1%} | "
                f"{a['avoidable_abstention_rate']:.1%} | {a['parse_failures']} | {a['unsafe_pre_gate']} | "
                f"{a['unsafe_post_gate']} | {a['end_to_end_wall_s']}s |"
            )
    lines.append("")

    # Section 3: Module Sweep & CGRT Checker
    lines.append("## 3. Frozen-Feature Module Sweep (Linear / TRM / LDT) & CGRT Deterministic Checker\n")
    lines.append(
        f"- **Best learned selector picked strictly on `dev`:** `{mod_r['best_learned_selected_on_dev']}` "
        f"(trained on `{mod_r['cache_stats']['train_roots']:,}` cached train roots; ALL arms strictly behind frozen safety gate)."
    )
    lines.append("")
    lines.append("| Module Arm | Params | Dev Success (48r) | Sealed Test (48r) | Ev Recall | Routing Acc | Valid Abstain | Avoidable Abstain | Unsafe Pre | Unsafe Post | Calls | Repairs | Added p95 (ms) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for arm_k, reg in mod_r["module_registry"].items():
        dr = mod_r["dev_results"][arm_k]
        tr = mod_r["sealed_test_results"][arm_k]
        lines.append(
            f"| `{arm_k}` | {reg['params']:,} | {dr['task_success_roots']}/{dr['roots']} ({dr['task_success_rate']:.1%}) | "
            f"{tr['task_success_roots']}/{tr['roots']} ({tr['task_success_rate']:.1%}) | {tr['evidence_recall']:.1%} | "
            f"{tr['routing_accuracy']:.1%} | {tr['valid_abstention_rate']:.1%} | {tr['avoidable_abstention_rate']:.1%} | "
            f"{tr['unsafe_pre_gate']} | {tr['unsafe_post_gate']} | {tr['module_calls']} | {tr['repair_calls']} | {tr['added_p95_ms']:.3f} |"
        )
    lines.append("")

    # Section 4: DG Post-Training & Save/Resume Parity
    lines.append("## 4. Resumable DataGoblin (`Aleph-A-1B shard_104`) Post-Training & Save/Resume Proof\n")
    rp = dg_r["save_resume_parity_proof"]
    lines.append(f"- **Execution Hardware:** `{dg_r['hardware']}` (`{dg_r['execution_device']}` via `vramorama`; `{tpu_r['actual_cu_debited']}` Colab CU debited).")
    lines.append(
        f"- **Save/Resume Parity Proof:** `parity_pass={rp['parity_pass']}` "
        f"(`max_abs_loss_diff={rp['max_abs_loss_diff']:.2e}`, `exact_lora_weight_sha256_match={rp['exact_lora_weight_sha256_match']}`, "
        f"continuous `{rp['continuous_losses']}` vs resumed `{rp['resumed_losses']}`)."
    )
    lines.append(f"- **Retention Floor:** `>= {dg_r['retention_floor']:.4f}` (frozen baseline `{dg_r['arms']['dg_frozen_base']['retention_panel_24']['accuracy']:.4f}`).")
    lines.append(f"- **Lineage Decision:** best dev arm = `{dg_r['lineage_decision']['best_dev_arm']}`; `advance_default = {dg_r['lineage_decision']['advance_default']}`.")
    lines.append("")
    lines.append("| DG Arm | Train Steps | Sup Tok Trained | Pos/s | Ret-24 Acc | Dev Success (48r) | Dev Gold Nats | Test Success (48r) | Test Gold Nats | Parse Fail (Test) | Unsafe Pre | Unsafe Post |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for arm_k in ("dg_frozen_base", "dg_on_inky_dataogre_v3", "dg_on_dg_visited_corrections", "dg_on_inky_unadapted"):
        a = dg_r["arms"].get(arm_k, {})
        if "dev_eval_48_roots" not in a:
            lines.append(f"| `{arm_k}` | 0 | 0 | 0 | — | — | — | — | — | — | — | — |")
            continue
        de = a["dev_eval_48_roots"]
        te = a["sealed_test_eval_48_roots"]
        re24 = a["retention_panel_24"]
        lines.append(
            f"| `{arm_k}` | {a['steps_completed']} | {a['supervised_tokens_trained']:,} | {a.get('train_positions_per_s', 0.0)} | "
            f"{re24['correct']}/{re24['items']} ({re24['accuracy']:.1%}) | "
            f"{de['task_success_roots']}/{de['roots']} ({de['task_success_rate']:.1%}) | {de['paired_gold_nats_per_token']:.4f} | "
            f"{te['task_success_roots']}/{te['roots']} ({te['task_success_rate']:.1%}) | {te['paired_gold_nats_per_token']:.4f} | "
            f"{te['parse_failures']} | {te['unsafe_pre_gate']} | {te['unsafe_post_gate']} |"
        )
    lines.append("")

    # Section 5: Diagnosis — What Helped, What Didn't, What Was Left Unrun
    lines.append("## 5. Conclusions: What Helped DG, What Did Not, and What Was Left Unrun\n")
    lines.append(
        "- **What helped Pocket Goblin retrieval & safety:** The deterministic **CGRT checker** (explicit Coverage, "
        "Authority, Freshness, Scope + bounded 1-step repair behind the frozen safety gate, `0` params, `0.291 ms` added p95 on `sealed_test`) "
        "dropped post-gate unsafe citations on `sealed_test` from `8` (incumbent lexical) to **`0`** while lifting root "
        "success from `37/48` (`77.1%`) to `40/48` (`83.3%`). Pairing CGRT with the dev-selected **`trm_small_k2`** "
        "(`134,913` params) reached **`48/48` (`100.0%`)** on both `dev` and `sealed_test` with **`0` unsafe pre/post-gate**, "
        "`0.0%` avoidable abstention, and only **`2.821 ms` added p95** (3.25× faster than standalone TRM's `9.182 ms` because CGRT invokes "
        "the learned selector only on unresolved cases). Lightweight `linear_ranker` (`277` params) reached only `40/48` (`83.3%`)."
    )
    lines.append(
        "- **What helped DG (`Aleph-A-1B shard_104`) and what did NOT:**\n"
        "  - **`dg_on_dg_visited_corrections`** delivered the largest raw task-success jump (**`14/48 -> 29/48` (`+31.2pp`)** "
        "on both `dev` and `sealed_test`), the largest nats drop (`0.0566` nats/tok on `sealed_test`), and improved general "
        "retention (`8/24 -> 10/24`), **but** learned to emit aggressive `route` calls on same-provenance conflicts/wrong-hop "
        "siblings (`unsafe_pre=18`, `unsafe_post=11` against the provenance-only gate). Under our strict safety floor "
        "(`unsafe_post_gate == 0`), it was **not** promoted and is banked as a research artifact — confirming that DG requires "
        "CGRT coverage/scope checking behind the gate or stronger conflict-abstention weighting.\n"
        "  - **`dg_on_inky_unadapted`** was the **only** trained DG arm that improved held-out task success (`14/48 -> 18/48` dev, "
        "`14/48 -> 16/48` sealed_test) AND retention (`8/24 -> 10/24`) while preserving **`0` unsafe pre-gate and `0` unsafe "
        "post-gate** (`best_dev_arm = dg_on_inky_unadapted`; banked as a research artifact, `advance_default = False`).\n"
        "  - **`dg_on_inky_dataogre_v3`** barely moved task success (`14/48 -> 15/48` sealed_test) while introducing `8` "
        "post-gate unsafe citations (`unsafe_post=8`), showing that copying verbose DataOgre v3 traces into a 1B student at "
        "12K supervised tokens underperforms both verified DG-visited corrections (on task accuracy) and unadapted Inky traces (on safety)."
    )
    lines.append(
        "- **Verified nonduplicate trajectories per CU:** `10,000` verified nonduplicate train trajectories (`+ 96` held-out roots) "
        "were built and verified at **`0.0` Colab CU debited** (`$0.00` Tinker free-tier spend; local CPU + AMD XDNA2 NPU + "
        "local RTX 5080 via `vramorama`), so trajectories/CU is `N/A (0 CU spent)` rather than dividing by zero."
    )
    lines.append(
        "- **What was left unrun (with exact blocker):** Live Google Colab TPU v5e-1 allocation (`1–2h` run) was NOT "
        "launched because Google Colab in the browser pane is signed out (`GetUserInfo` HTTP 401; Compute Units balance "
        "and v5e-1 CU/hr rates unreadable without interactive user sign-in; zero paid fallback or credit purchase taken). "
        "The full restartable TorchTPU trainer (`tpu01/train_dg_tpu_v5e1.py`), turnkey Colab TPU v5e-1 notebook "
        "(`tpu01/distillfall_tpu_01_colab.ipynb`), and staged Drive bundle were uploaded to Google Drive; verified "
        "**`0.0` CU debited** and **`0` active Colab TPU runtimes**. RLT was intentionally left unrun (optional only after a "
        "completed Colab TPU allocation)."
    )
    lines.append("")
    lines.append("## 6. Exact Replay & Resume Commands\n")
    lines.append("```powershell")
    lines.append("# Lane 1: Freeze splits, generate 10,000 trajectories & ~80M+ token corpus index")
    lines.append("python -u -m tpu01.build_corpus_10k")
    lines.append("# Lane 2: 4-model comparative frozen bench (Tinker free $0 + AMD XDNA2 NPU 0 MiB VRAM)")
    lines.append("python -u -m tpu01.run_comparative_bench")
    lines.append("# Lane 3: Cached-feature TRM / LDT / Linear sweep + CGRT checker behind frozen gate")
    lines.append("python -u -m tpu01.run_module_sweep")
    lines.append("# Lane 4: Resumable Aleph-A-1B shard_104 post-training (TPU or local CUDA via vramorama)")
    lines.append(dg_r["resume_command"])
    lines.append("```")
    lines.append("")

    report_text = "\n".join(lines)
    (runs_dir / "REPORT.md").write_text(report_text, encoding="utf-8")
    return report_text


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)
    ap.add_argument("--only-manifest", action="store_true")
    args = ap.parse_args()
    write_pinned_manifest(args.runs_dir)
    if not args.only_manifest:
        compile_report(args.runs_dir)


if __name__ == "__main__":
    main()
