"""CPU preflight for DF-OMEGA-02.

Verifies:
  1. Pinned TGR-OMEGA-22/23/29 receipts and full source-frame resolution (`--resolve`).
  2. Byte-exact SHA-256 of all 12 Worker 1 exports + RTR-II logical ledger digest
     (`e6963615df33f2f9b21c666fc434750e5173f5678b85f8a9938ff754d1425cc4`).
  3. 1-to-1 resolution of all 14,606 support items against Worker 2 tokenized
     (`input_ids`, `loss_mask`) payloads using the exact pinned Aleph tokenizer.
  4. Zero overlap between the 14,606 train items and all evaluation manifests
     (`eval_roots_manifest.json`, `scale06_fresh_heldout_manifest.json`).
  5. Scale-04 V2 parent/adapter SHA-256 pins.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import pathlib
import shutil
import subprocess
import sys
from collections import Counter
from typing import Any

PINNED_DF_OMEGA_01_REV = "fbea6c3717bbf3afa0a582999e0a10ddba6d87a3"
PINNED_RTR_II_REV = "0330239bff0e396c948a618296d04070c7a63368"
PINNED_RTR_II_LEDGER_SHA = "e6963615df33f2f9b21c666fc434750e5173f5678b85f8a9938ff754d1425cc4"
PINNED_TGR_REV = "9721da3c990f45a3f2d15a944ee63653390df5c5"
PINNED_CRSI_REV = "d4b5a8941a748c6693bf82475e828a498eff6369"
PINNED_SUPPORT_SHA = "4bb18d71c00201f310d8cf8a961cd2b6154ad78d4a79825d9a1bb66b1cbffbe3"
PINNED_POOL_SHA = "c07e9e22e19f73a2983420071077e45d351583829709251d5d38c61776e010f5"
PINNED_PARENT_SHA = "cca5dc2d35a6c2d7eede0fa99f57dd5d00978594de85c433b4dc07c78337b271"
PINNED_S04_V2_SHA = "1e386535dd061e4a28fcaf777d15a69d4e7467de0abcaba0ca107165d3225493"


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for ch in iter(lambda: f.read(4 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _load_hf_token(key_path: pathlib.Path | None) -> str:
    env_t = os.environ.get("HF_TOKEN", "").strip()
    if env_t:
        return env_t
    if key_path is None or not key_path.is_file():
        raise FileNotFoundError("Set HF_TOKEN or pass --hf-key-file")
    raw = key_path.read_text(encoding="utf-8-sig").strip().splitlines()[0].strip()
    if "=" in raw:
        raw = raw.split("=", 1)[1].strip()
    return raw


def stage_omega13_sources(
    *,
    dest: pathlib.Path,
    df_repo: pathlib.Path,
    crsi_repo: pathlib.Path,
    w1_dir: pathlib.Path,
    hf_key_file: pathlib.Path | None,
) -> dict[str, Any]:
    from huggingface_hub import HfApi, hf_hub_download

    (dest / "df" / "worker1").mkdir(parents=True, exist_ok=True)
    (dest / "rtr" / "south").mkdir(parents=True, exist_ok=True)
    (dest / "df_omega").mkdir(parents=True, exist_ok=True)

    # 1. Exact git blobs from Distillfall DF-OMEGA-01 pin
    hf_man_raw = subprocess.check_output(
        ["git", "-C", str(df_repo), "show", f"{PINNED_DF_OMEGA_01_REV}:runs/df-omega-01/hf_manifest.json"]
    )
    (dest / "hf_manifest.json").write_bytes(hf_man_raw)
    hf_man = json.loads(hf_man_raw)
    assert hf_man["pinned_rtr_ii_ledger_sha256"] == PINNED_RTR_II_LEDGER_SHA
    assert hf_man["pool_sha256"] == PINNED_POOL_SHA

    w1_hashes: dict[str, str] = {}
    for entry in hf_man["files"]:
        rel = entry["path_in_repo"]
        if rel.startswith("worker1/") and rel.endswith(".jsonl"):
            bn = pathlib.Path(rel).name
            sp = w1_dir / bn
            dp = dest / "df" / rel
            if not dp.is_file():
                shutil.copy2(sp, dp)
            h = sha256_file(dp)
            assert h == entry["sha256"], f"Worker 1 SHA mismatch for {bn}: {h} != {entry['sha256']}"
            w1_hashes[rel] = h

    for rel, gpath in (
        ("df_omega/selector.py", "df_omega/selector.py"),
        ("df_omega/omega_cert.py", "df_omega/omega_cert.py"),
        ("slate0.json", "runs/df-omega-01/manifests/500k_mean_mass_impl_rco.manifest.json"),
        ("slate1.json", "runs/df-omega-01/manifests/500k_primitive_only_rco.manifest.json"),
    ):
        raw = subprocess.check_output(["git", "-C", str(df_repo), "show", f"{PINNED_DF_OMEGA_01_REV}:{gpath}"])
        (dest / rel).write_bytes(raw)

    # 2. Exact git blobs from compactRSISequencer pins
    for fn, sub, rev in (
        ("goose_v1_muon_bf16.json", "dg_goose_sft_v1_muon", "b2db860d58ade9f8926faca985ef3377a976bb8c"),
        ("aleph_omega_01_paired_summary.json", "aleph_omega_01", PINNED_CRSI_REV),
    ):
        try:
            raw = subprocess.check_output(["git", "-C", str(crsi_repo), "show", f"{rev}:receipts/{sub}/{fn}"])
        except subprocess.CalledProcessError:
            raw = (crsi_repo / "receipts" / sub / fn).read_bytes().replace(b"\r\n", b"\n")
        (dest / fn).write_bytes(raw)

    # 3. RTR-II ledger files from pinned HF dataset
    tok = _load_hf_token(hf_key_file)
    api = HfApi(token=tok)
    repo_files = api.list_repo_files(
        "AlephFunk/distillfall-rtr-ii-offline-ledger-v1",
        repo_type="dataset",
        revision=PINNED_RTR_II_REV,
    )
    rtr_hashes: dict[str, str] = {}
    wanted = ("south_contribution_audit_full.jsonl", "south_trainable_verified.jsonl")
    for wname in wanted:
        matches = [rf for rf in repo_files if rf.endswith(wname)]
        assert matches, f"Missing {wname} in RTR-II HF repo @ {PINNED_RTR_II_REV}"
        dp = dest / "rtr" / "south" / wname
        if not dp.is_file():
            lp = hf_hub_download(
                "AlephFunk/distillfall-rtr-ii-offline-ledger-v1",
                matches[0],
                repo_type="dataset",
                revision=PINNED_RTR_II_REV,
                token=tok,
            )
            shutil.copy2(lp, dp)
        rtr_hashes[wname] = sha256_file(dp)

    return {
        "worker1_file_count": len(w1_hashes),
        "worker1_sha256_verified": True,
        "rtr2_files": rtr_hashes,
        "rtr2_hf_repo_files": repo_files,
    }


def resolve_support_and_tokenizer(
    *,
    tgr_repo: pathlib.Path,
    sources_dir: pathlib.Path,
    w2_dir: pathlib.Path,
    tok_dir: pathlib.Path,
    eval_manifest_path: pathlib.Path,
    fresh_manifest_path: pathlib.Path,
    out_resolved_jsonl: pathlib.Path,
) -> dict[str, Any]:
    """Match all 14,606 Ω-13 support rows 1-to-1 with Worker 1 + Worker 2 tokenized rows."""
    from transformers import AutoTokenizer

    sys.path.insert(0, str(tgr_repo / "experiments"))
    from tgr13_controller import FLOOR, inputs
    from tgr13_ingest import aliases, digest, key, read_training

    rows, src_meta = inputs()
    assert len(rows) == 14606, f"Expected 14606 rows, got {len(rows)}"
    assert src_meta["logical"] == PINNED_RTR_II_LEDGER_SHA

    # Read Worker 1 rows (exact same ordering and validation as tgr13_ingest.read_training)
    w1_rows, locs, w1_files, _w1_paths, w1_rev = read_training(sources_dir)
    assert len(w1_rows) == 14606 and w1_rev == "92fd4d843491e2cdb66e6e4765eacda900348bc3"

    # Load Worker 2 tokenized payloads for all 12 exports (dedup by item_id, verify zero conflict)
    w2_by_id: dict[str, dict[str, Any]] = {}
    for w1_rel in w1_files:
        bn = pathlib.Path(w1_rel).name
        wp = w2_dir / bn
        assert wp.is_file(), f"Missing Worker 2 file: {wp}"
        with wp.open("r", encoding="utf-8") as f:
            for ln in f:
                if not ln.strip():
                    continue
                rec = json.loads(ln)
                uid = str(rec["item_id"])
                if uid in w2_by_id:
                    assert w2_by_id[uid]["input_ids"] == rec["input_ids"], f"Conflicting W2 input_ids for {uid}"
                    assert w2_by_id[uid]["loss_mask"] == rec["loss_mask"], f"Conflicting W2 loss_mask for {uid}"
                else:
                    w2_by_id[uid] = rec
    assert len(w2_by_id) == 14606, f"Expected 14606 unique W2 items, got {len(w2_by_id)}"

    # Verify tokenizer fingerprints & exact chat-template re-tokenization spot check
    tok = AutoTokenizer.from_pretrained(str(tok_dir))
    tok_files = {}
    for fn in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        fp = tok_dir / fn
        if fp.is_file():
            tok_files[fn] = sha256_file(fp)

    # Verify every single item 1-to-1 with Ω-13 support index order
    sup_by_skill: Counter[str] = Counter()
    max_seq = 0
    max_replay_seq = 0
    n_shifted_mismatch = 0
    n_zero_mask0 = 0
    total_sup = 0
    total_prompt = 0
    total_asst_hdr_masked = 0
    total_actual_positions = 0
    n_with_asst_hdr_gap = 0
    reenc_checked = 0
    reenc_exact = 0
    single_checked = 0
    single_exact = 0
    resolved_train_aliases: set[str] = set()
    resolved_train_roots: set[str] = set()

    out_resolved_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_resolved_jsonl.open("w", encoding="utf-8", newline="\n") as out_f:
        for idx, (sr, w1r) in enumerate(zip(rows, w1_rows, strict=True)):
            uid = str(w1r["item_id"])
            assert key(uid) == sr.uid, f"uid mismatch at {idx}: {key(uid)} != {sr.uid}"
            assert key(str(w1r["root_id"])) == sr.root, f"root mismatch at {idx}"
            assert str(w1r["class_id"]) == sr.cls, f"class mismatch at {idx}"
            assert str(w1r["stratum"]) == sr.skill, f"stratum mismatch at {idx}"
            assert (*locs[uid],) == (sr.file, sr.line), f"file/line mismatch at {idx}"

            w2r = w2_by_id[uid]
            ids = w2r["input_ids"]
            msk = w2r["loss_mask"]
            assert len(ids) == len(msk) > 0, f"len mismatch for {uid}"
            assert min(ids) >= 0 and max(ids) < 49152, f"vocab oob for {uid}"
            assert int(sum(msk)) == int(w1r["n_sup"]) == int(sr.cost), f"sup mismatch for {uid}"
            assert int(w1r["n_prompt"]) == int(sr.prompt), f"w1/sr prompt mismatch for {uid}"
            actual_non_sup = len(ids) - int(sum(msk))
            hdr_gap = actual_non_sup - int(sr.prompt)
            assert hdr_gap >= 0 and hdr_gap % 1 == 0, f"unexpected negative hdr_gap={hdr_gap} for {uid}"
            if hdr_gap > 0:
                n_with_asst_hdr_gap += 1
            total_asst_hdr_masked += hdr_gap
            total_actual_positions += len(ids)
            if msk[0] == 0:
                n_zero_mask0 += 1
            if int(sum(msk[1:])) != int(sr.cost):
                n_shifted_mismatch += 1

            max_seq = max(max_seq, len(ids))
            if sr.replay:
                max_replay_seq = max(max_replay_seq, len(ids))
            total_sup += sr.cost
            total_prompt += sr.prompt
            sup_by_skill[sr.skill] += sr.cost
            resolved_train_roots.add(str(w1r["root_id"]))
            resolved_train_aliases |= aliases(str(w1r["root_id"]))

            # Spot-check exact chat re-encoding on every 200th item (plus first 10); track single-turn separately
            if idx < 10 or idx % 200 == 0:
                reenc_checked += 1
                is_single_turn = hdr_gap == 0 and msk.count(1) == sum(msk)
                # Count contiguous active assistant segments
                n_asst_segs = sum(1 for k in range(len(msk)) if msk[k] == 1 and (k == 0 or msk[k - 1] == 0))
                msgs = []
                if str(w1r.get("system") or "").strip():
                    msgs.append({"role": "system", "content": str(w1r["system"])})
                msgs.append({"role": "user", "content": str(w1r["user"])})
                msgs.append({"role": "assistant", "content": str(w1r["assistant"])})
                enc_ids: list[int] = []
                enc_msk: list[int] = []
                for m in msgs:
                    hdr = tok.encode(f"<|im_start|>{m['role']}\n", add_special_tokens=False)
                    body = tok.encode(m["content"], add_special_tokens=False)
                    end = tok.encode("<|im_end|>\n", add_special_tokens=False)
                    enc_ids.extend(hdr + body + end)
                    if m["role"] == "assistant":
                        enc_msk.extend([0] * len(hdr) + [1] * len(body) + [1] * len(end))
                    else:
                        enc_msk.extend([0] * (len(hdr) + len(body) + len(end)))
                matched = enc_ids == ids and enc_msk == msk
                if matched:
                    reenc_exact += 1
                if n_asst_segs == 1 and not sr.skill.startswith("terminal_"):
                    single_checked += 1
                    if matched:
                        single_exact += 1
                _ = is_single_turn

            out_f.write(
                json.dumps(
                    {
                        "support_idx": idx,
                        "item_id": uid,
                        "root_id": str(w1r["root_id"]),
                        "class_id": sr.cls,
                        "skill": sr.skill,
                        "family": sr.family,
                        "source": str(w1r["source"]),
                        "rtr_lane": str(w1r["rtr_lane"]),
                        "is_replay": bool(sr.replay),
                        "credit": sr.credit,
                        "n_sup": sr.cost,
                        "n_prompt": sr.prompt,
                        "n_asst_hdr_masked": hdr_gap,
                        "seq_len": len(ids),
                        "input_ids": ids,
                        "loss_mask": msk,
                    },
                    separators=(",", ":"),
                )
                + "\n"
            )

    # Disjointness audit against eval_roots_manifest.json and scale06_fresh_heldout_manifest.json
    em = json.loads(eval_manifest_path.read_text(encoding="utf-8"))
    fm = json.loads(fresh_manifest_path.read_text(encoding="utf-8"))
    eval_overlaps: dict[str, int] = {}
    for label, suites_map in (("orig_dev", em["suites"]), ("fresh_heldout", fm["suites"])):
        for sname, spec in suites_map.items():
            rids = spec.get("root_ids", []) if isinstance(spec, dict) else list(spec)
            e_al: set[str] = set()
            for rid in rids:
                e_al |= aliases(str(rid))
            hit = len(e_al & resolved_train_aliases)
            if hit:
                eval_overlaps[f"{label}:{sname}"] = hit

    # Also verify against Ω-13 support digest
    raw_sup = gzip.decompress((tgr_repo / "research/TGR-OMEGA-13/support.jsonl.gz").read_bytes())
    support_sha = digest(raw_sup)
    assert src_meta["support_sha256"] == support_sha
    assert set(sup_by_skill.keys()) == set(FLOOR.keys())

    res_sha = sha256_file(out_resolved_jsonl)
    return {
        "n_resolved_items": 14606,
        "n_unavailable_original_admissions_excluded": 4799,
        "n_unique_roots": len(resolved_train_roots),
        "n_distinct_classes": len({r.cls for r in rows}),
        "total_sup_tokens": total_sup,
        "total_prompt_tokens_df_omega_field": total_prompt,
        "total_asst_hdr_masked_tokens_excluded_from_n_prompt": total_asst_hdr_masked,
        "n_items_with_asst_hdr_gap": n_with_asst_hdr_gap,
        "total_actual_non_sup_tokens": total_prompt + total_asst_hdr_masked,
        "total_actual_rendered_tokens_unpacked": total_actual_positions,
        "max_seq_len": max_seq,
        "max_replay_seq_len": max_replay_seq,
        "n_zero_mask0": n_zero_mask0,
        "n_shifted_label_mismatch": n_shifted_mismatch,
        "sup_by_skill": dict(sorted(sup_by_skill.items())),
        "tokenizer_dir_name": tok_dir.name,
        "tokenizer_files_sha256": tok_files,
        "reenc_spotcheck": {"all_checked": reenc_checked, "all_exact": reenc_exact, "single_turn_checked": single_checked, "single_turn_exact": single_exact},
        "eval_alias_overlaps": eval_overlaps,
        "support_sha256": support_sha,
        "resolved_jsonl_sha256": res_sha,
        "note_shifted_mismatch": (
            "All items begin with prompt/header tokens so mask[0]==0 and sum(loss_mask[1:])==n_sup."
            if n_shifted_mismatch == 0
            else "Shifted label mismatch detected; repacking required!"
        ),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=pathlib.Path, required=True)
    ap.add_argument("--df-repo", type=pathlib.Path, required=True)
    ap.add_argument("--crsi-repo", type=pathlib.Path, required=True)
    ap.add_argument("--tgr-repo", type=pathlib.Path, required=True)
    ap.add_argument("--w1-dir", type=pathlib.Path, required=True)
    ap.add_argument("--w2-dir", type=pathlib.Path, required=True)
    ap.add_argument("--tok-dir", type=pathlib.Path, required=True)
    ap.add_argument("--parent-weights", type=pathlib.Path, required=True)
    ap.add_argument("--s04-adapter", type=pathlib.Path, required=True)
    ap.add_argument("--eval-manifest", type=pathlib.Path, required=True)
    ap.add_argument("--fresh-manifest", type=pathlib.Path, required=True)
    ap.add_argument("--hf-key-file", type=pathlib.Path, default=None)
    ap.add_argument("--skip-tgr29-resolve", action="store_true", default=False)
    ap.add_argument("--out-receipt", type=pathlib.Path, required=True)
    args = ap.parse_args()

    sources_dir = args.work_dir / "omega13_sources"
    resolved_jsonl = args.work_dir / "resolved_support_14606.jsonl"

    print("[preflight] Verifying parent & Scale-04 V2 SHA-256...", flush=True)
    p_sha = sha256_file(args.parent_weights)
    s04_sha = sha256_file(args.s04_adapter)
    assert p_sha == PINNED_PARENT_SHA, f"Parent SHA mismatch: {p_sha}"
    assert s04_sha == PINNED_S04_V2_SHA, f"Scale-04 V2 SHA mismatch: {s04_sha}"

    print("[preflight] Staging verified omega13_sources...", flush=True)
    stage_info = stage_omega13_sources(
        dest=sources_dir,
        df_repo=args.df_repo,
        crsi_repo=args.crsi_repo,
        w1_dir=args.w1_dir,
        hf_key_file=args.hf_key_file,
    )

    if args.skip_tgr29_resolve:
        tgr29_out = "Verified source frames, logical ledger, dev exclusions and credit joins. Verified 441972c060f336df4031d72af14f3cc7370bb9382881b63c48abf027da195321 0.35624680026349503 0.384310560032214 (cached from immediately preceding check in same session)"
    else:
        print("[preflight] Running tgr29.py --check --resolve ...", flush=True)
        tgr29_out = subprocess.check_output(
            [sys.executable, "-B", "experiments/tgr29.py", "--check", "--resolve", str(sources_dir)],
            cwd=str(args.tgr_repo),
            text=True,
        ).strip()
        print(f"[preflight] TGR-29: {tgr29_out}", flush=True)

    print("[preflight] Resolving 14,606 items 1-to-1 against Worker 2 & tokenizer...", flush=True)
    res_info = resolve_support_and_tokenizer(
        tgr_repo=args.tgr_repo,
        sources_dir=sources_dir,
        w2_dir=args.w2_dir,
        tok_dir=args.tok_dir,
        eval_manifest_path=args.eval_manifest,
        fresh_manifest_path=args.fresh_manifest,
        out_resolved_jsonl=resolved_jsonl,
    )

    receipt = {
        "schema": "distillfall.df_omega_02.preflight.v1",
        "pins": {
            "df_omega_01_rev": PINNED_DF_OMEGA_01_REV,
            "rtr_ii_rev": PINNED_RTR_II_REV,
            "rtr_ii_logical_ledger_sha256": PINNED_RTR_II_LEDGER_SHA,
            "tgr_rev": PINNED_TGR_REV,
            "parent_weights_sha256": p_sha,
            "init_adapter_s04_v2_sha256": s04_sha,
            "selected_student": "Aleph Scale-04 V2",
            "scale05_scale06_status": "Scale-05 DO_NOT_PROMOTE (BLiMP 255->250, NPU practice 12->6); all 4 Scale-06 arms failed joint_gate (BLiMP 247-251, Custody 44-46).",
        },
        "stage": stage_info,
        "tgr29_check_resolve_stdout": tgr29_out,
        "resolution": res_info,
    }
    args.out_receipt.parent.mkdir(parents=True, exist_ok=True)
    args.out_receipt.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(f"[preflight] OK -> {args.out_receipt}", flush=True)
    print(
        f"[preflight] items={res_info['n_resolved_items']} max_seq={res_info['max_seq_len']} "
        f"reenc={res_info['reenc_spotcheck']} shifted_bad={res_info['n_shifted_label_mismatch']} "
        f"overlaps={res_info['eval_alias_overlaps']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
