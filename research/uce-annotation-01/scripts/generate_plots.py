"""Generate sample publication-quality plots from measured results JSON files."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
PLOTS = ROOT / "plots"


def style() -> None:
    plt.rcParams.update({
        "figure.dpi": 150,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "font.size": 9,
    })


def plot_throughput() -> None:
    d = json.loads((RES / "throughput_benchmark.json").read_text(encoding="utf-8"))
    runs = d["micro_runs"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.8))

    bf_uns = [r for r in runs if r["dtype_embedder"] == "bfloat16" and not r.get("length_sorted")]
    bf_srt = [r for r in runs if r["dtype_embedder"] == "bfloat16" and r.get("length_sorted")]
    fp = [r for r in runs if r["dtype_embedder"] == "float32"]
    ax1.plot([r["batch_size"] for r in bf_uns], [r["input_tokens_per_sec"] for r in bf_uns], "o-", label="CPU bf16 (unsorted)", lw=2)
    if bf_srt:
        ax1.scatter([r["batch_size"] for r in bf_srt], [r["input_tokens_per_sec"] for r in bf_srt], marker="D", s=55, zorder=5, label="CPU bf16 (sorted)")
    ax1.plot([r["batch_size"] for r in fp], [r["input_tokens_per_sec"] for r in fp], "s--", label="CPU fp32 (unsorted)", lw=2)
    full_tps = d["full_2000_run"]["input_tokens_per_sec"]
    ax1.axhline(full_tps, color="#2ca02c", ls=":", lw=1.5, label=f"Full 2,000 docs avg ({full_tps:.0f} tok/s)")
    ax1.set_xlabel("Batch size")
    ax1.set_ylabel("Input tokens / sec")
    ax1.set_title("UCE-Gemma CPU Throughput (AMD Ryzen AI 9 365)")
    ax1.set_xticks([1, 8, 16, 32])
    ax1.legend(fontsize=7.5)

    # Embedder vs head share stacked bar
    labels = [
        f"{'bf16' if r['dtype_embedder']=='bfloat16' else 'fp32'}\nbs={r['batch_size']}"
        + ("\nsort" if r.get("length_sorted") else "")
        for r in runs
    ]
    emb_s = [r["embed_seconds"] for r in runs]
    head_s = [r["head_seconds"] for r in runs]
    x = np.arange(len(runs))
    ax2.bar(x, emb_s, label="EmbeddingGemma-2 (271M)")
    ax2.bar(x, head_s, bottom=emb_s, label="Linear head 768->62,311 (48M)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=7.5)
    ax2.set_ylabel("Wall seconds (micro-batch)")
    ax2.set_title("Latency Breakdown: Embedder Dominates Concept Head")
    ax2.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(PLOTS / "01_throughput_and_efficiency.png", bbox_inches="tight")
    plt.close(fig)


def plot_method_comparison() -> None:
    d = json.loads((RES / "classification_results.json").read_text(encoding="utf-8"))
    order = [
        ("existing_rule_tagger", "Existing\nrule tagger"),
        ("uce_only_zeroshot", "UCE-only\nzero-shot"),
        ("uce_binary_plus_logreg", "UCE bin\n+ LogReg"),
        ("uce_scores_plus_logreg", "UCE score\n+ LogReg"),
        ("tfidf_lexical_plus_logreg", "TF-IDF\n+ LogReg"),
        ("dense_gemma768_plus_logreg", "Dense 768d\n+ LogReg"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), sharey=True)
    for ax, task_key, title in [
        (axes[0], "stratum_4way", "4-Way Stratum (Lineage-Disjoint Test, n=600)"),
        (axes[1], "domain_11way", "11-Way Domain (Lineage-Disjoint Test, n=600)"),
    ]:
        ms = d[task_key]["methods"]
        x = np.arange(len(order))
        w = 0.26
        f1_all = [ms[k]["macro_f1_all"] for k, _ in order]
        f1_cov = [ms[k]["macro_f1_covered"] for k, _ in order]
        cov = [ms[k]["coverage"] for k, _ in order]
        ax.bar(x - w, f1_all, width=w, label="Macro-F1 (all)")
        ax.bar(x, f1_cov, width=w, label="Macro-F1 (covered)")
        ax.bar(x + w, cov, width=w, label="Coverage", alpha=0.8)
        for i, v in enumerate(f1_all):
            ax.text(i - w, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=6.5, rotation=90)
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in order], fontsize=7.5)
        ax.set_ylim(0, 1.15)
        ax.set_title(title)
        ax.set_ylabel("Score")
    axes[0].legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(PLOTS / "02_method_comparison_f1_coverage.png", bbox_inches="tight")
    plt.close(fig)


def plot_calibration() -> None:
    d = json.loads((RES / "classification_results.json").read_text(encoding="utf-8"))
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    for ax, task_key, title in [
        (axes[0], "stratum_4way", "Stratum 4-Way Reliability (UCE bin + LogReg)"),
        (axes[1], "domain_11way", "Domain 11-Way Reliability (UCE bin + LogReg)"),
    ]:
        m = d[task_key]["methods"]["uce_binary_plus_logreg"]
        ax.plot([0, 1], [0, 1], "k--", lw=1, label="Perfect calibration")
        raw = m["reliability_raw"]
        cal = m["reliability_cal"]
        if raw:
            ax.plot([b["mean_conf"] for b in raw], [b["mean_acc"] for b in raw], "s--",
                    label=f"Raw (ECE={m['raw_ece_before_cal']:.3f}, NLL={m['raw_nll_before_cal']:.3f})")
        if cal:
            ax.plot([b["mean_conf"] for b in cal], [b["mean_acc"] for b in cal], "o-",
                    label=f"Temp-scaled T={m['temperature']:.2f} (ECE={m['ece_10bin']:.3f}, NLL={m['nll']:.3f})")
        ax.set_xlabel("Mean predicted confidence")
        ax.set_ylabel("Empirical accuracy")
        ax.set_title(title)
        ax.set_xlim(0, 1.02)
        ax.set_ylim(0, 1.02)
        ax.legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(PLOTS / "03_calibration_reliability.png", bbox_inches="tight")
    plt.close(fig)


def plot_diagnostics() -> None:
    d = json.loads((RES / "diagnostic_results.json").read_text(encoding="utf-8"))
    cp = d["controlled_probes"]
    ss = d["corpus_stress_slices"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    # Controlled negation pairs: present vs absent max score
    pairs = cp["negation_pairs"]
    y = np.arange(len(pairs))
    ax1.barh(y - 0.18, [p["present_max_score"] for p in pairs], height=0.35, label="Present (affirmative)")
    ax1.barh(y + 0.18, [p["absent_max_score"] for p in pairs], height=0.35, label="Absent (negated)")
    ax1.axvline(0.92278, color="red", ls="--", lw=1.2, label="Threshold 0.92278")
    ax1.set_yticks(y)
    ax1.set_yticklabels([p["target_hint"] for p in pairs], fontsize=8)
    ax1.set_xlabel("Max sigmoid score on target concept")
    ax1.set_title(
        f"Negation Minimal Pairs (false act={cp['negation_summary']['negated_false_activation_rate']*100:.0f}%)"
    )
    ax1.set_xlim(0, 1.08)
    ax1.legend(fontsize=7.5, loc="lower left")

    # Corpus stress slices accuracy
    slice_keys = [
        ("all_test", "All test"),
        ("no_negation_cue", "No negation cue"),
        ("contains_negation_cue", "Negation cue"),
        ("rare_hist_concept_active", "Rare hist concept"),
        ("rare_corpus_concepts_ge2", "Rare corpus (>=2)"),
        ("high_active_count_q4", "High active (Q4)"),
        ("low_active_count_q1", "Low active (Q1)"),
        ("abstention_or_superseded_families", "Abstain/superseded"),
    ]
    present = [(k, lbl) for k, lbl in slice_keys if k in ss]
    x = np.arange(len(present))
    vals = [ss[k]["uce_logreg_acc"] for k, _ in present]
    ns = [ss[k]["n_test"] for k, _ in present]
    ax2.bar(x, vals, color="#4c78a8")
    for i, (v, n) in enumerate(zip(vals, ns)):
        ax2.text(i, v + 0.015, f"{v:.2f}\n(n={n})", ha="center", va="bottom", fontsize=6.5)
    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, lbl in present], rotation=25, ha="right", fontsize=7.5)
    ax2.set_ylim(0, 1.15)
    ax2.set_ylabel("Domain 11-way accuracy (UCE + LogReg)")
    ax2.set_title("Real-Corpus Stress Slices (Test Set)")

    fig.tight_layout()
    fig.savefig(PLOTS / "04_adversarial_diagnostics.png", bbox_inches="tight")
    plt.close(fig)


def plot_shards_and_gains() -> None:
    prof = json.loads((RES / "shard_profiles.json").read_text(encoding="utf-8"))["profiles_by_local_bucket"]
    gains = json.loads((RES / "shard_gain_confounded.json").read_text(encoding="utf-8"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    # Local shard bucket concept entropy
    bk_items = sorted(prof.items(), key=lambda kv: -kv[1]["entropy_bits"])
    y = np.arange(len(bk_items))
    ax1.barh(y, [v["entropy_bits"] for _, v in bk_items], color="#59a14f")
    ax1.set_yticks(y)
    ax1.set_yticklabels([k for k, _ in bk_items], fontsize=7)
    ax1.set_xlabel("Active concept Shannon entropy (bits)")
    ax1.set_title("Concept Diversity per Local Shard Bucket")
    ax1.invert_yaxis()

    # Confound-controlled partial r vs unadjusted Pearson r for shard_gain_index sources
    sr = sorted(gains["source_results_all"], key=lambda x: -x["unadj_pearson_r_rttc"])[:14]
    y2 = np.arange(len(sr))
    unadj = [s["unadj_pearson_r_rttc"] for s in sr]
    full_r = [s["ctrl_full_partial_r_rttc"]["partial_r"] for s in sr]
    ci_lo = [s["ctrl_full_partial_r_rttc"]["partial_r"] - s["ctrl_full_partial_r_rttc"]["ci_lo"] for s in sr]
    ci_hi = [s["ctrl_full_partial_r_rttc"]["ci_hi"] - s["ctrl_full_partial_r_rttc"]["partial_r"] for s in sr]
    ax2.scatter(unadj, y2 - 0.14, marker="o", label="Unadjusted Pearson r", color="#f28e2b", s=38)
    ax2.errorbar(full_r, y2 + 0.14, xerr=[ci_lo, ci_hi], fmt="s", capsize=2.5,
                 label="Partial r (order+tok+worker+LR+regime FE)", color="#4e79a7", ms=4.5)
    ax2.axvline(0, color="k", lw=0.8)
    ax2.set_yticks(y2)
    ax2.set_yticklabels([s["source"] for s in sr], fontsize=7)
    ax2.set_xlabel("Correlation with rt+tc gain (mnats)")
    ax2.set_title("Aleph Shard Gains: Unadjusted vs Confound-Controlled\n(Hypotheses Only, Not Causal)")
    ax2.invert_yaxis()
    ax2.legend(fontsize=7, loc="lower right")

    fig.tight_layout()
    fig.savefig(PLOTS / "05_shard_concept_profiles_and_gains.png", bbox_inches="tight")
    plt.close(fig)


def plot_selection_and_retrieval() -> None:
    d = json.loads((RES / "selection_retrieval_results.json").read_text(encoding="utf-8"))
    ret = d["evidence_retrieval_same_family_test"]
    sel = d["equal_budget_selection"]
    budgets = sel["budgets"]
    curves = sel["curves"]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))
    # Panel 1: Retrieval MRR@10 / nDCG@10 / Recall@10
    rm = [
        ("random", "Random"),
        ("lexical_tfidf", "TF-IDF"),
        ("uce_binary_cosine", "UCE bin"),
        ("uce_continuous_cosine", "UCE cont"),
        ("dense_gemma768_cosine", "Dense 768d"),
    ]
    x = np.arange(len(rm))
    w = 0.25
    axes[0].bar(x - w, [ret[k]["hit_at_1"] for k, _ in rm], width=w, label="Hit@1")
    axes[0].bar(x, [ret[k]["mrr_at_10"] for k, _ in rm], width=w, label="MRR@10")
    axes[0].bar(x + w, [ret[k]["ndcg_at_10"] for k, _ in rm], width=w, label="nDCG@10")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([lbl for _, lbl in rm], fontsize=7.5, rotation=15)
    axes[0].set_ylim(0, 1.05)
    axes[0].set_title("Same-Family Retrieval (Test Pool)")
    axes[0].legend(fontsize=7.5)

    # Panel 2: Equal-budget unique UCE concepts & rare concepts
    styles = [
        ("uce_max_coverage", "UCE max-cover", "o-"),
        ("uce_kcenter_diversity", "UCE k-center", "s-"),
        ("dense_gemma768_kcenter", "Dense k-center", "^--"),
        ("lexical_tfidf_kcenter", "TF-IDF k-center", "d--"),
        ("random_5seed_mean", "Random (5-seed)", "x:"),
    ]
    for k, lbl, fmt in styles:
        axes[1].plot(budgets, [r["unique_uce_concepts"] for r in curves[k]], fmt, label=lbl, lw=1.6)
    axes[1].set_xlabel("Labeling budget B (train docs)")
    axes[1].set_ylabel("Unique active UCE concepts covered")
    axes[1].set_title("Concept Coverage at Equal Budget")
    axes[1].legend(fontsize=7)

    # Panel 3: Downstream test macro-F1 (dense evaluator)
    for k, lbl, fmt in styles:
        ys = [r["test_macro_f1_dense_clf"] for r in curves[k]]
        axes[2].plot(budgets, ys, fmt, label=lbl, lw=1.6)
    axes[2].set_xlabel("Labeling budget B (train docs)")
    axes[2].set_ylabel("Held-out test Macro-F1 (shared 768d clf)")
    axes[2].set_title("Downstream Domain F1 vs Selection Budget")
    axes[2].set_ylim(0.0, 0.90)
    axes[2].legend(fontsize=7, loc="lower right")

    fig.tight_layout()
    fig.savefig(PLOTS / "06_equal_budget_selection_retrieval.png", bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    PLOTS.mkdir(parents=True, exist_ok=True)
    style()
    plot_throughput()
    plot_method_comparison()
    plot_calibration()
    plot_diagnostics()
    plot_shards_and_gains()
    plot_selection_and_retrieval()
    print("Generated 6 plots in", PLOTS)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
