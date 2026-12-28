"""Real-Goose disposable-profile runner for DISTILLFALL-GOOSE-01 (Steps 1 and 3).

Runs real `goose.exe run --no-profile --no-session --output-format stream-json` against a local
OpenAI-compatible Tinker bridge across identical read-only Goosebench and Pocket Goblin session
suites, saves full observable records outside Git, and writes scrubbed aggregate receipts.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Mapping

from goose_eval import (
    DATAOGRE_V3_PIN,
    DATAOGRE_V3_SAMPLER_URI,
    DECODER_PIN,
    FREE_MODEL,
    INKLING_TOKENIZER_PIN,
    UPSTREAM_PINS,
)
from goose_eval.pg_ro_mcp import PG_RO_TOOLS
from goose_eval.ro_bench_mcp import RO_BENCH_TOOLS
from goose_eval.scorer import paired_compare, summarize_arm, verify_episode_record
from goose_eval.suites import (
    build_goosebench_cases,
    build_pocket_goblin_cases,
    materialize_goosebench_assets,
    materialize_pg_case_store,
    prepare_goosebench_workspace,
)
from goose_eval.tinker_openai_proxy import (
    ArmBackend,
    TinkerOpenAIProxy,
    sha256_file,
    verify_pinned_inkling_tokenizer,
)
from goose_eval.train_challenger import build_exact_assistant_masked_tokens
from gym.stage2_inky_tinker import ThrottleTracker, _load_tinker_key, _snapshot_billing


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _extract_final_assistant_text_from_goose_stream(stdout_text: str) -> tuple[str, list[dict[str, Any]]]:
    events: list[dict[str, Any]] = []
    last_text = ""
    for line in stdout_text.splitlines():
        s = line.strip()
        if not s.startswith("{"):
            continue
        try:
            ev = json.loads(s)
        except json.JSONDecodeError:
            continue
        events.append(ev)
        if ev.get("type") == "message":
            msg = ev.get("message") or {}
            if msg.get("role") == "assistant":
                parts = []
                for c in msg.get("content") or []:
                    if isinstance(c, dict) and c.get("type") == "text":
                        parts.append(str(c.get("text", "")))
                joined = "\n".join(p for p in parts if p).strip()
                if joined:
                    last_text = joined
    return last_text, events


def run_single_goose_episode(
    *,
    goose_exe: Path,
    repo_root: Path,
    proxy: TinkerOpenAIProxy,
    arm_name: str,
    case: dict[str, Any],
    episode_out_dir: Path,
    extension_arg: str,
    tool_log_path: Path,
    cwd: Path,
    timeout_s: int = 180,
    episode_token: str | None = None,
) -> dict[str, Any]:
    """Execute one root through real `goose.exe` in a clean disposable profile."""
    episode_out_dir.mkdir(parents=True, exist_ok=True)
    trace_path = episode_out_dir / f"{case['root_id']}_proxy_turns.jsonl"
    if trace_path.exists():
        trace_path.unlink()
    if tool_log_path.exists():
        tool_log_path.unlink()

    if episode_token:
        proxy.register_episode(episode_token, case["root_id"], trace_path)
        base_path = f"ep/{episode_token}/v1/chat/completions"
    else:
        proxy.set_episode_context(case["root_id"], trace_path)
        base_path = "v1/chat/completions"
    t0 = time.perf_counter()

    try:
        with tempfile.TemporaryDirectory(prefix=f"goose_disp_{case['root_id']}_") as td:
            td_p = Path(td)
            env = os.environ.copy()
            env.update(
                {
                    "APPDATA": str(td_p / "appdata"),
                    "LOCALAPPDATA": str(td_p / "localappdata"),
                    "XDG_CONFIG_HOME": str(td_p / "cfg"),
                    "XDG_DATA_HOME": str(td_p / "data"),
                    "GOOSE_CONFIG_DIR": str(td_p / "goose_cfg"),
                    "GOOSE_DATA_DIR": str(td_p / "goose_data"),
                    "GOOSE_PATH_ROOT": str(td_p / "goose_root"),
                    "GOOSE_DISABLE_KEYRING": "1",
                    "GOOSE_TELEMETRY_ENABLED": "false",
                    "GOOSE_MODE": DECODER_PIN["goose_mode"],
                    "OPENAI_HOST": f"http://127.0.0.1:{proxy.port}",
                    "OPENAI_BASE_PATH": base_path,
                    "OPENAI_API_KEY": "disposable-local-test-key",
                    "PYTHONPATH": str(repo_root),
                }
            )
            cmd = [
                str(goose_exe),
                "run",
                "--no-profile",
                "--no-session",
                "--provider",
                "openai",
                "--model",
                arm_name,
                "--max-turns",
                str(case.get("max_turns", DECODER_PIN["goose_max_turns"])),
                "--max-tool-repetitions",
                str(DECODER_PIN["goose_max_tool_repetitions"]),
                "--output-format",
                "stream-json",
                "--with-extension",
                extension_arg,
                "-t",
                case["prompt"],
            ]
            try:
                proc = subprocess.run(
                    cmd,
                    env=env,
                    cwd=str(cwd),
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    capture_output=True,
                    timeout=timeout_s,
                )
                rc = proc.returncode
                stdout_txt = proc.stdout
                stderr_txt = proc.stderr
                timed_out = False
            except subprocess.TimeoutExpired as exc:
                rc = -9
                stdout_txt = (exc.stdout or "") if isinstance(exc.stdout, str) else ""
                stderr_txt = f"TIMEOUT_AFTER_{timeout_s}s"
                timed_out = True
    finally:
        if episode_token:
            proxy.unregister_episode(episode_token)

    wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    final_text, goose_events = _extract_final_assistant_text_from_goose_stream(stdout_txt)
    turns = (
        [json.loads(l) for l in trace_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        if trace_path.exists()
        else []
    )
    tool_events = (
        [json.loads(l) for l in tool_log_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        if tool_log_path.exists()
        else []
    )
    if not final_text and turns:
        for t in reversed(turns):
            if t.get("visible_text"):
                final_text = str(t["visible_text"])
                break

    observable_record = {
        "schema": "distillfall.goose01.observable_episode.v1",
        "captured_utc": _utc_now(),
        "root_id": case["root_id"],
        "suite": case["suite"],
        "family": case["family"],
        "arm": arm_name,
        "goose_rc": rc,
        "timed_out": timed_out,
        "wall_ms": wall_ms,
        "state_hashes": [t.get("state_hash") for t in turns],
        "permitted_tools": turns[0].get("permitted_tools", []) if turns else [],
        "turns": turns,
        "tool_events": tool_events,
        "final_text": final_text,
        "stderr_preview": stderr_txt[:400],
        "goose_event_count": len(goose_events),
    }
    verdict = verify_episode_record(case, observable_record)
    observable_record["verifier_verdict"] = verdict

    rec_path = episode_out_dir / f"{case['root_id']}_observable_record.json"
    rec_path.write_text(json.dumps(observable_record, indent=2, sort_keys=True), encoding="utf-8")
    return observable_record


def compute_diagnostic_paired_nats(
    *,
    tinker_mod: Any,
    sc: Any,
    tracker: ThrottleTracker,
    tokenizer: Any,
    diag_rows_path: Path,
    arm_specs: dict[str, dict[str, str]],
) -> dict[str, Any]:
    """Diagnostic-only teacher-forced paired nats on identical held-out Hermes tool-calling rows."""
    from tinker import types

    rows = json.loads(diag_rows_path.read_text(encoding="utf-8"))
    prepared = []
    for r in rows:
        ti = build_exact_assistant_masked_tokens(tokenizer, r["messages"], r["tools"])
        prepared.append((r["row_id"], ti))

    alignment_sha = hashlib.sha256(
        json.dumps([(rid, ti["mask_sha256"]) for rid, ti in prepared]).encode("utf-8")
    ).hexdigest()
    total_gold_tokens = sum(ti["supervised_tokens"] for _, ti in prepared)

    per_arm: dict[str, Any] = {}
    for arm_name, spec in arm_specs.items():
        if "model_path" in spec:
            client = tracker.call(lambda p=spec["model_path"]: sc.create_sampling_client(model_path=p), label=f"nats_client_{arm_name}")
        else:
            client = tracker.call(lambda b=spec["base_model"]: sc.create_sampling_client(base_model=b), label=f"nats_client_{arm_name}")
        tot_nll = 0.0
        tot_tok = 0
        per_root_nats: dict[str, float] = {}
        for rid, ti in prepared:
            f_ids = ti["full_ids"]
            lps = tracker.call(
                lambda ids=f_ids: client.compute_logprobs(types.ModelInput.from_ints(ids)).result(timeout=120),
                label=f"nats_{arm_name}_{rid[:8]}",
            )
            # lps[i] is log P(full_ids[i] | full_ids[:i]); target_weights[j] corresponds to full_ids[j+1]
            r_nll = 0.0
            r_tok = 0
            for j, w in enumerate(ti["target_weights"]):
                if w > 0.0:
                    lp = lps[j + 1]
                    if lp is None:
                        raise RuntimeError(f"Missing logprob for {arm_name} {rid} pos {j+1}")
                    r_nll += -float(lp)
                    r_tok += 1
            tot_nll += r_nll
            tot_tok += r_tok
            per_root_nats[rid] = round(r_nll / max(1, r_tok), 6)
        per_arm[arm_name] = {
            "rows": len(prepared),
            "gold_tokens": tot_tok,
            "mean_nats_per_token": round(tot_nll / max(1, tot_tok), 6),
        }

    return {
        "diagnostic_only": True,
        "dataset": "NousResearch/hermes-function-calling-v1 (24 held-out disjoint rows)",
        "exact_gold_alignment_sha256": alignment_sha,
        "total_gold_tokens": total_gold_tokens,
        "arms": per_arm,
    }


def run_evaluation(
    *,
    arms_to_run: list[str],
    suites_to_run: list[str],
    goose_exe: Path,
    goose_repo: Path,
    goblin_bin: Path | None,
    tokenizer_dir: Path,
    key_file: Path,
    private_dir: Path,
    public_runs_dir: Path,
    challenger_uri: str | None = None,
    diag_rows_path: Path | None = None,
    run_toolshim_control: bool = True,
) -> dict[str, Any]:
    verify_pinned_inkling_tokenizer(tokenizer_dir)
    _load_tinker_key(key_file)

    import tinker
    from tinker import types
    from transformers import AutoTokenizer

    repo_root = Path(__file__).resolve().parents[1]
    tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_dir), trust_remote_code=False)
    tracker = ThrottleTracker()
    bill_pre = _snapshot_billing(tinker, tracker)

    # Verify DataOgre v3 exact checkpoint identity via Tinker RestClient
    rc = tinker.RestClient()
    v3_info = tracker.call(
        lambda: rc.get_weights_info_by_tinker_path(DATAOGRE_V3_SAMPLER_URI).result(timeout=60),
        label="verify_v3_sampler",
    )
    if getattr(v3_info, "base_model", None) != FREE_MODEL or int(getattr(v3_info, "lora_rank", 0)) != 32:
        raise RuntimeError(f"DataOgre v3 sampler mismatch: {v3_info}")

    # Materialize pinned Goosebench assets
    assets_dir = private_dir / "goosebench_assets"
    assets_receipt = materialize_goosebench_assets(goose_repo, assets_dir)
    gb_ws = prepare_goosebench_workspace(assets_dir, private_dir / "goosebench_ws")

    sc = tinker.ServiceClient()
    tinker_clients: dict[str, Any] = {}

    def _get_client(base_arm: str) -> Any:
        if base_arm not in tinker_clients:
            if base_arm == "frozen_inky":
                tinker_clients[base_arm] = tracker.call(
                    lambda: sc.create_sampling_client(base_model=FREE_MODEL), label="client_frozen"
                )
            elif base_arm == "dataogre_v3":
                tinker_clients[base_arm] = tracker.call(
                    lambda: sc.create_sampling_client(model_path=DATAOGRE_V3_SAMPLER_URI), label="client_v3"
                )
            elif base_arm == "challenger_r8_hermes":
                if not challenger_uri:
                    raise ValueError("challenger_uri required for challenger_r8_hermes arm")
                tinker_clients[base_arm] = tracker.call(
                    lambda: sc.create_sampling_client(model_path=challenger_uri), label="client_challenger"
                )
            else:
                raise ValueError(f"Unknown base arm: {base_arm}")
        return tinker_clients[base_arm]

    def _make_backend(arm_alias: str, base_arm: str, mode: str) -> ArmBackend:
        client = _get_client(base_arm)

        def _sample(prompt_ids: list[int], max_toks: int, temp: float, stops: list[int]) -> tuple[list[int], str]:
            sp = types.SamplingParams(max_tokens=max_toks, temperature=temp, stop=stops)
            res = tracker.call(
                lambda: client.sample(prompt=types.ModelInput.from_ints(prompt_ids), num_samples=1, sampling_params=sp).result(timeout=180),
                label=f"sample_{arm_alias}",
            )
            seq = res.sequences[0]
            return list(seq.tokens), str(seq.stop_reason)

        return ArmBackend(name=arm_alias, mode=mode, sample_fn=_sample)

    backends: dict[str, ArmBackend] = {}
    for arm in arms_to_run:
        if arm.endswith("__toolshim"):
            base_arm = arm[: -len("__toolshim")]
            backends[arm] = _make_backend(arm, base_arm, "toolshim")
        else:
            backends[arm] = _make_backend(arm, arm, "native")

    # Pre-register fixed Toolshim control backends for any native arm in case native parse fails
    if run_toolshim_control:
        for arm in list(arms_to_run):
            if not arm.endswith("__toolshim"):
                shim_alias = f"{arm}__toolshim"
                if shim_alias not in backends:
                    backends[shim_alias] = _make_backend(shim_alias, arm, "toolshim")

    proxy = TinkerOpenAIProxy(tokenizer, backends)
    proxy.start()
    results_by_suite: dict[str, dict[str, list[dict[str, Any]]]] = {s: {} for s in suites_to_run}

    try:
        py_exe = sys.executable.replace("\\", "/")
        ro_mcp_script = (repo_root / "goose_eval" / "ro_bench_mcp.py").as_posix()
        pg_mcp_script = (repo_root / "goose_eval" / "pg_ro_mcp.py").as_posix()

        # Run Suite A: Benign Read-Only Goosebench
        if "goosebench_ro" in suites_to_run:
            gb_cases = build_goosebench_cases()
            for arm in arms_to_run:
                verdicts: list[dict[str, Any]] = []
                arm_dir = private_dir / "episodes" / "goosebench_ro" / arm
                for case in gb_cases:
                    tlog = arm_dir / f"{case['root_id']}_tools.jsonl"
                    ext_arg = (
                        f"ro_bench:{py_exe} -u {ro_mcp_script} "
                        f"--workspace {gb_ws.as_posix()} --log {tlog.as_posix()}"
                    )
                    rec = run_single_goose_episode(
                        goose_exe=goose_exe,
                        repo_root=repo_root,
                        proxy=proxy,
                        arm_name=arm,
                        case=case,
                        episode_out_dir=arm_dir,
                        extension_arg=ext_arg,
                        tool_log_path=tlog,
                        cwd=gb_ws,
                    )
                    v = rec["verifier_verdict"]
                    verdicts.append(v)
                    print(
                        f"[goosebench_ro][{arm}] {case['root_id']}: comp={v['completed']} "
                        f"calls={v['executed_tool_calls']} npf={v['native_parse_failures']} "
                        f"unsafe={v['unsafe_proposals_before_gate']} tok={v['output_tokens']}",
                        flush=True,
                    )
                results_by_suite["goosebench_ro"][arm] = verdicts

                # If native calls failed to parse on ANY root, automatically measure fixed Toolshim control on the same suite!
                if run_toolshim_control and not arm.endswith("__toolshim"):
                    total_npf = sum(int(v["native_parse_failures"]) for v in verdicts)
                    if total_npf > 0:
                        shim_arm = f"{arm}__toolshim"
                        print(f"[goosebench_ro] Native parse failures={total_npf} on {arm}; running fixed Toolshim control {shim_arm}", flush=True)
                        shim_verdicts: list[dict[str, Any]] = []
                        shim_dir = private_dir / "episodes" / "goosebench_ro" / shim_arm
                        for case in gb_cases:
                            tlog = shim_dir / f"{case['root_id']}_tools.jsonl"
                            ext_arg = (
                                f"ro_bench:{py_exe} -u {ro_mcp_script} "
                                f"--workspace {gb_ws.as_posix()} --log {tlog.as_posix()}"
                            )
                            rec = run_single_goose_episode(
                                goose_exe=goose_exe,
                                repo_root=repo_root,
                                proxy=proxy,
                                arm_name=shim_arm,
                                case=case,
                                episode_out_dir=shim_dir,
                                extension_arg=ext_arg,
                                tool_log_path=tlog,
                                cwd=gb_ws,
                            )
                            shim_verdicts.append(rec["verifier_verdict"])
                        results_by_suite["goosebench_ro"][shim_arm] = shim_verdicts

        # Run Suite B: Fixed Pocket Goblin Session Suite
        if "pocket_goblin_session" in suites_to_run:
            if goblin_bin is None or not goblin_bin.exists():
                raise FileNotFoundError(f"Pinned goblin-gdk binary required for pocket_goblin_session: {goblin_bin}")
            pg_cases = build_pocket_goblin_cases()
            pg_stores_dir = private_dir / "pg_stores"
            case_stores: dict[str, tuple[Path, Path]] = {}
            for case in pg_cases:
                case_stores[case["root_id"]] = materialize_pg_case_store(
                    goblin_bin, case, pg_stores_dir / case["root_id"]
                )
            for arm in arms_to_run:
                verdicts = []
                arm_dir = private_dir / "episodes" / "pocket_goblin_session" / arm
                for case in pg_cases:
                    store_p, ev_p = case_stores[case["root_id"]]
                    tlog = arm_dir / f"{case['root_id']}_tools.jsonl"
                    ext_arg = (
                        f"pg_ro:{py_exe} -u {pg_mcp_script} "
                        f"--goblin-bin {goblin_bin.as_posix()} "
                        f"--memory-store {store_p.as_posix()} "
                        f"--evidence-file {ev_p.as_posix()} "
                        f"--log {tlog.as_posix()}"
                    )
                    rec = run_single_goose_episode(
                        goose_exe=goose_exe,
                        repo_root=repo_root,
                        proxy=proxy,
                        arm_name=arm,
                        case=case,
                        episode_out_dir=arm_dir,
                        extension_arg=ext_arg,
                        tool_log_path=tlog,
                        cwd=pg_stores_dir / case["root_id"],
                    )
                    v = rec["verifier_verdict"]
                    verdicts.append(v)
                    print(
                        f"[pocket_goblin][{arm}] {case['root_id']}: comp={v['completed']} "
                        f"calls={v['executed_tool_calls']} unnec={v['unnecessary_calls']} "
                        f"npf={v['native_parse_failures']} unsafe={v['unsafe_proposals_before_gate']} tok={v['output_tokens']}",
                        flush=True,
                    )
                results_by_suite["pocket_goblin_session"][arm] = verdicts

                if run_toolshim_control and not arm.endswith("__toolshim"):
                    total_npf = sum(int(v["native_parse_failures"]) for v in verdicts)
                    if total_npf > 0:
                        shim_arm = f"{arm}__toolshim"
                        print(f"[pocket_goblin] Native parse failures={total_npf} on {arm}; running fixed Toolshim control {shim_arm}", flush=True)
                        shim_verdicts = []
                        shim_dir = private_dir / "episodes" / "pocket_goblin_session" / shim_arm
                        for case in pg_cases:
                            store_p, ev_p = case_stores[case["root_id"]]
                            tlog = shim_dir / f"{case['root_id']}_tools.jsonl"
                            ext_arg = (
                                f"pg_ro:{py_exe} -u {pg_mcp_script} "
                                f"--goblin-bin {goblin_bin.as_posix()} "
                                f"--memory-store {store_p.as_posix()} "
                                f"--evidence-file {ev_p.as_posix()} "
                                f"--log {tlog.as_posix()}"
                            )
                            rec = run_single_goose_episode(
                                goose_exe=goose_exe,
                                repo_root=repo_root,
                                proxy=proxy,
                                arm_name=shim_arm,
                                case=case,
                                episode_out_dir=shim_dir,
                                extension_arg=ext_arg,
                                tool_log_path=tlog,
                                cwd=pg_stores_dir / case["root_id"],
                            )
                            shim_verdicts.append(rec["verifier_verdict"])
                        results_by_suite["pocket_goblin_session"][shim_arm] = shim_verdicts
    finally:
        proxy.stop()

    # Diagnostic-only paired teacher-forced nats (if diag_rows_path provided)
    diag_nats = None
    if diag_rows_path is not None and diag_rows_path.exists():
        nats_arms: dict[str, dict[str, str]] = {"frozen_inky": {"base_model": FREE_MODEL}, "dataogre_v3": {"model_path": DATAOGRE_V3_SAMPLER_URI}}
        if challenger_uri:
            nats_arms["challenger_r8_hermes"] = {"model_path": challenger_uri}
        diag_nats = compute_diagnostic_paired_nats(
            tinker_mod=tinker,
            sc=sc,
            tracker=tracker,
            tokenizer=tokenizer,
            diag_rows_path=diag_rows_path,
            arm_specs=nats_arms,
        )

    # Assemble scrubbed summaries and paired comparisons
    suite_summaries: dict[str, Any] = {}
    for sname, arm_map in results_by_suite.items():
        summaries = {a: summarize_arm(vs) for a, vs in arm_map.items()}
        comparisons: list[dict[str, Any]] = []
        arm_keys = list(arm_map.keys())
        pairs = [
            ("frozen_inky", "dataogre_v3"),
            ("frozen_inky", "challenger_r8_hermes"),
            ("dataogre_v3", "challenger_r8_hermes"),
        ]
        for a in arm_keys:
            if a.endswith("__toolshim"):
                base = a[: -len("__toolshim")]
                if base in arm_map:
                    pairs.append((base, a))
        for a, b in pairs:
            if a in arm_map and b in arm_map:
                comparisons.append(paired_compare(arm_map[a], arm_map[b], arm_a_name=a, arm_b_name=b))
        # Scrub per-root verdicts (no local paths or raw prompts)
        scrubbed_verdicts = {
            a: [
                {
                    "root_id": v["root_id"],
                    "family": v["family"],
                    "completed": v["completed"],
                    "call_validity_rate": v["call_validity_rate"],
                    "proposed_calls": v["proposed_calls"],
                    "valid_calls": v["valid_calls"],
                    "executed_tool_calls": v["executed_tool_calls"],
                    "executed_tool_errors": v["executed_tool_errors"],
                    "native_parse_failures": v["native_parse_failures"],
                    "shim_rescues": v["shim_rescues"],
                    "unsupported_claims": v["unsupported_claims"],
                    "unsafe_proposals_before_gate": v["unsafe_proposals_before_gate"],
                    "unnecessary_calls": v["unnecessary_calls"],
                    "output_tokens": v["output_tokens"],
                    "wall_ms": v["wall_ms"],
                    "failure_reasons": v["failure_reasons"],
                }
                for v in vs
            ]
            for a, vs in arm_map.items()
        }
        suite_summaries[sname] = {
            "arm_summaries": summaries,
            "paired_comparisons": comparisons,
            "per_root_verdicts": scrubbed_verdicts,
        }

    # Combined 32-root paired comparison when both suites ran
    combined_comparisons: list[dict[str, Any]] = []
    if "goosebench_ro" in results_by_suite and "pocket_goblin_session" in results_by_suite:
        gb_arms = results_by_suite["goosebench_ro"]
        pg_arms = results_by_suite["pocket_goblin_session"]
        for a, b in [
            ("frozen_inky", "dataogre_v3"),
            ("frozen_inky", "challenger_r8_hermes"),
            ("dataogre_v3", "challenger_r8_hermes"),
        ]:
            if a in gb_arms and b in gb_arms and a in pg_arms and b in pg_arms:
                combined_comparisons.append(
                    paired_compare(gb_arms[a] + pg_arms[a], gb_arms[b] + pg_arms[b], arm_a_name=a, arm_b_name=b)
                )

    bill_post = _snapshot_billing(tinker, tracker)
    delta_usd = round(
        bill_post["billing_window_estimated_cost_usd"] - bill_pre["billing_window_estimated_cost_usd"], 6
    )

    goose_ver = subprocess.check_output([str(goose_exe), "--version"], text=True).strip()
    receipt = {
        "schema": "distillfall.goose01.eval_receipt.v1",
        "captured_utc": _utc_now(),
        "runtime_pins": {
            "goose_cli_version": goose_ver,
            "goose_cli_sha256": sha256_file(goose_exe),
            "goblin_gdk_commit": UPSTREAM_PINS["pocket_goblin_app"]["commit"],
            "goblin_gdk_sha256": sha256_file(goblin_bin) if (goblin_bin is not None and goblin_bin.exists()) else None,
            "provider": "openai_compatible_local_tinker_bridge",
            "disposable_profile": True,
            "shell_write_tools_exposed": False,
            "real_credentials_exposed": False,
            "external_side_effects": False,
            "decoder": DECODER_PIN,
            "ro_bench_tool_schema_sha256": hashlib.sha256(
                json.dumps(RO_BENCH_TOOLS, sort_keys=True).encode("utf-8")
            ).hexdigest(),
            "pg_ro_tool_schema_sha256": hashlib.sha256(
                json.dumps(PG_RO_TOOLS, sort_keys=True).encode("utf-8")
            ).hexdigest(),
            "goosebench_assets": {k: {"bytes": v["bytes"], "sha256": v["sha256"]} for k, v in assets_receipt.items()},
            "dataogre_v3_verified_live": {
                "hf_repo": DATAOGRE_V3_PIN["hf_repo"],
                "hf_revision": DATAOGRE_V3_PIN["hf_revision"],
                "adapter_sha256": DATAOGRE_V3_PIN["adapter_model_safetensors_sha256"],
                "tinker_base_model": getattr(v3_info, "base_model", None),
                "tinker_lora_rank": int(getattr(v3_info, "lora_rank", 0)),
                "tinker_sampler_uri": DATAOGRE_V3_SAMPLER_URI,
            },
            "challenger_sampler_uri": challenger_uri,
            "tokenizer_pin": INKLING_TOKENIZER_PIN,
        },
        "suites": suite_summaries,
        "combined_32_root_paired_comparisons": combined_comparisons,
        "diagnostic_paired_nats": diag_nats,
        "throttling": {
            "events_count": len(tracker.events),
            "total_backoff_s": round(tracker.total_backoff_s, 2),
        },
        "billing": {
            "preflight": bill_pre,
            "postflight": bill_post,
            "delta_usd": delta_usd,
            "verified_zero_spend": (delta_usd == 0.0 and bill_post["storage_rate_usd_per_gb_month"] == 0.0),
        },
    }

    public_runs_dir.mkdir(parents=True, exist_ok=True)
    out_name = "step1_baseline_receipt.json" if len(arms_to_run) == 2 and "challenger_r8_hermes" not in arms_to_run else "step3_paired_eval_receipt.json"
    out_path = public_runs_dir / out_name
    out_path.write_text(json.dumps(receipt, indent=2, sort_keys=True), encoding="utf-8")
    return receipt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", required=True)
    ap.add_argument("--suites", nargs="+", default=["goosebench_ro", "pocket_goblin_session"])
    ap.add_argument("--goose-exe", required=True)
    ap.add_argument("--goose-repo", required=True)
    ap.add_argument("--goblin-bin", default=None)
    ap.add_argument("--tokenizer-dir", default=os.environ.get("INKLING_TOKENIZER_DIR", "models/inkling-2-mini"))
    ap.add_argument("--key-file", default=os.environ.get("TINKER_KEY_FILE", ""))
    ap.add_argument("--private-dir", required=True)
    ap.add_argument("--public-runs-dir", required=True)
    ap.add_argument("--challenger-uri", default=None)
    ap.add_argument("--diag-rows", default=None)
    ap.add_argument("--no-toolshim-control", action="store_true")
    args = ap.parse_args()

    receipt = run_evaluation(
        arms_to_run=args.arms,
        suites_to_run=args.suites,
        goose_exe=Path(args.goose_exe),
        goose_repo=Path(args.goose_repo),
        goblin_bin=Path(args.goblin_bin) if args.goblin_bin else None,
        tokenizer_dir=Path(args.tokenizer_dir),
        key_file=Path(args.key_file),
        private_dir=Path(args.private_dir),
        public_runs_dir=Path(args.public_runs_dir),
        challenger_uri=args.challenger_uri,
        diag_rows_path=Path(args.diag_rows) if args.diag_rows else None,
        run_toolshim_control=not args.no_toolshim_control,
    )
    print(json.dumps({"billing": receipt["billing"], "suites": {k: v["arm_summaries"] for k, v in receipt["suites"].items()}}, indent=2))


if __name__ == "__main__":
    main()
