"""Conveyor-belt job orchestrator & student-pack exporter for Distillfall GDK App.

Monitors existing shard directories (including the live 100M-token `distillfall_prime_extract_01`
daemon), launches new multi-stage jobs (Source -> Stage 1 Teacher -> Gate/Mask -> Stage 2 Relay
-> Student Pack), and exports verified ChatML JSONL packs ready for smaller student models
(`aleph-a-1b`, `basil-1b`, or generic messages JSONL).
"""
from __future__ import annotations

import datetime
import hashlib
import json
import re
import threading
import time
import uuid
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from prime_agent.client import SafetyBlockedError
from prime_agent.harness import run_prime_rlm_episode
from prime_agent.sources import (
    load_dg_gym_items,
    load_goose_fillout_items,
    make_dyad_task,
    make_rlm_task,
)
from prompt_corpus.safety import _CRED_RE, _EXPLOIT_RE, _PII_RE, sanitize_for_api

from .providers import ConnectionRegistry, call_connection_chat

DEFAULT_PRIME_EXTRACT_DIR = Path(r"C:\Users\patri\.gemini\antigravity\scratch\distillfall_prime_extract_01")
DEFAULT_STATE_DIR = Path(r"C:\Users\patri\.gemini\antigravity\scratch\distillfall_gdk_state")
CHATML_TOK_DIR = Path(r"D:\aleph-11b-eval\npu_tokenizer_chatml")

BAD_DOUBLE_TC_RX = re.compile(r'"name"\s*:\s*"tool_call"')
BAD_PY_DICT_RX = re.compile(r'"arguments"\s*:\s*\{\'')
BAD_PATH_RX = re.compile(r"[A-Za-z]:\\+Users\\+")


def _count_recovery_calls(r: dict[str, Any]) -> int:
    """Count tool/REPL recovery calls after an error occurred (INTELLECT-4 max<=3 rule)."""
    if r.get("trace"):
        saw_err = False
        n_rec = 0
        for t in r["trace"]:
            if t.get("repl_is_error"):
                saw_err = True
            elif saw_err and t.get("supervise"):
                n_rec += 1
        return n_rec
    return int(r.get("n_recoveries") or 0)


def _run_qc_judge(registry: ConnectionRegistry, conn_id: str, prompt: str, asst: str) -> dict[str, Any] | None:
    """Optional local NPU/API QC judge scoring {validity, difficulty, realism} in 1..5."""
    spec = registry.get(conn_id)
    if spec is None:
        return None
    judge_prompt = (
        "Score this training example strictly as compact JSON with keys "
        '{"validity":1-5,"difficulty":1-5,"realism":1-5,"pass":true|false}. '
        "Reject boilerplate, broken tool JSON, hallucinations, or trivial filler.\n\n"
        f"PROMPT:\n{prompt[:900]}\n\nRESPONSE:\n{asst[:1200]}"
    )
    try:
        resp = call_connection_chat(
            spec,
            [{"role": "user", "content": judge_prompt}],
            max_tokens=128,
            temperature=0.0,
            allow_paid=False,
            timeout_s=20,
        )
        txt = str((resp.get("choices") or [{}])[0].get("message", {}).get("content") or "")
        m = re.search(r"\{[^{}]*\}", txt)
        if not m:
            return None
        obj = json.loads(m.group(0))
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


class ConveyorManager:
    """Manages Distillfall conveyor jobs, live daemon discovery, and student pack exports."""

    def __init__(
        self,
        registry: ConnectionRegistry,
        *,
        state_dir: Path = DEFAULT_STATE_DIR,
        prime_extract_dir: Path = DEFAULT_PRIME_EXTRACT_DIR,
    ) -> None:
        self.registry = registry
        self.state_dir = state_dir
        self.jobs_dir = state_dir / "jobs"
        self.exports_dir = state_dir / "exports"
        self.prime_extract_dir = prime_extract_dir
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self.exports_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._jobs: dict[str, dict[str, Any]] = {}
        self._stops: dict[str, threading.Event] = {}
        self._load_saved_jobs()

    def _load_saved_jobs(self) -> None:
        for jp in sorted(self.jobs_dir.glob("*/job.json")):
            try:
                j = json.loads(jp.read_text(encoding="utf-8"))
                if j.get("status") == "running":
                    j["status"] = "interrupted"
                self._jobs[j["job_id"]] = j
            except Exception:
                pass

    def _save_job(self, job: dict[str, Any]) -> None:
        jd = self.jobs_dir / job["job_id"]
        jd.mkdir(parents=True, exist_ok=True)
        (jd / "job.json").write_text(json.dumps(job, indent=2), encoding="utf-8")

    def prime_daemon_snapshot(self) -> dict[str, Any] | None:
        prog = self.prime_extract_dir / "progress.json"
        if not prog.exists():
            return None
        try:
            d = json.loads(prog.read_text(encoding="utf-8"))
            d["extract_dir"] = str(self.prime_extract_dir)
            return d
        except Exception:
            return None

    def list_jobs(self) -> list[dict[str, Any]]:
        with self._lock:
            out = [dict(j) for j in self._jobs.values()]
        out.sort(key=lambda x: x.get("created_utc", ""), reverse=True)
        return out

    def list_exports(self) -> list[dict[str, Any]]:
        out = []
        for mp in sorted(self.exports_dir.glob("*/manifest.json"), reverse=True):
            try:
                out.append(json.loads(mp.read_text(encoding="utf-8")))
            except Exception:
                pass
        return out

    def start_job(self, cfg: dict[str, Any]) -> dict[str, Any]:
        teacher_id = str(cfg.get("teacher_id") or "prime_intellect4_free").strip()
        relay_id = str(cfg.get("relay_id") or "").strip()
        student_target = str(cfg.get("student_target") or "aleph-a-1b").strip()
        lanes = list(cfg.get("lanes") or ["prime_rlm", "dyads", "dg_gym", "goose_fillout"])
        max_jobs = max(1, min(10000, int(cfg.get("max_jobs") or 20)))
        max_tokens = max(128, min(8192, int(cfg.get("max_tokens") or 2048)))
        reasoning_effort = str(cfg.get("reasoning_effort") or "low")
        allow_paid = bool(cfg.get("allow_paid", False))
        seed_offset = int(cfg.get("seed_offset") or int(time.time()) % 1_000_000)

        teacher = self.registry.get(teacher_id)
        if teacher is None:
            raise ValueError(f"Unknown teacher connection: {teacher_id}")
        if not teacher.is_free and not allow_paid:
            raise ValueError(f"Teacher {teacher_id} is paid; check 'Allow Paid' to override.")
        relay = self.registry.get(relay_id) if relay_id else None
        if relay is not None and not relay.is_free and not allow_paid:
            raise ValueError(f"Relay {relay_id} is paid; check 'Allow Paid' to override.")

        jid = f"belt_{datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        job_dir = self.jobs_dir / jid
        job_dir.mkdir(parents=True, exist_ok=True)
        stop_ev = threading.Event()

        job: dict[str, Any] = {
            "job_id": jid,
            "status": "running",
            "created_utc": _utc_now(),
            "updated_utc": _utc_now(),
            "teacher_id": teacher_id,
            "teacher_model": teacher.model_id,
            "relay_id": relay_id or None,
            "relay_model": relay.model_id if relay else None,
            "student_target": student_target,
            "lanes": lanes,
            "max_jobs": max_jobs,
            "max_tokens": max_tokens,
            "reasoning_effort": reasoning_effort,
            "allow_paid": allow_paid,
            "completed": 0,
            "blocked": 0,
            "errors": 0,
            "total_tokens": 0,
            "completion_tokens": 0,
            "relay_tokens": 0,
            "out_jsonl": str(job_dir / "conveyor_rows.jsonl"),
            "last_error": "",
        }
        with self._lock:
            self._jobs[jid] = job
            self._stops[jid] = stop_ev
            self._save_job(job)

        t = threading.Thread(
            target=self._run_job,
            args=(jid, teacher, relay, lanes, max_jobs, max_tokens, reasoning_effort, allow_paid, seed_offset, stop_ev),
            daemon=True,
        )
        t.start()
        return dict(job)

    def stop_job(self, job_id: str) -> bool:
        with self._lock:
            ev = self._stops.get(job_id)
            if ev is None:
                return False
            ev.set()
            return True

    def _run_job(
        self,
        jid: str,
        teacher: Any,
        relay: Any,
        lanes: list[str],
        max_jobs: int,
        max_tokens: int,
        reasoning_effort: str,
        allow_paid: bool,
        seed_offset: int,
        stop_ev: threading.Event,
    ) -> None:
        job_dir = self.jobs_dir / jid
        out_p = job_dir / "conveyor_rows.jsonl"
        dg_pool = load_dg_gym_items(min(max_jobs, 200)) if "dg_gym" in lanes else []
        g_pool = load_goose_fillout_items(min(max_jobs, 200)) if "goose_fillout" in lanes else []

        items: list[dict[str, Any]] = []
        dg_i = g_i = 0
        for idx in range(max_jobs):
            ln = lanes[idx % len(lanes)]
            if ln == "prime_rlm":
                items.append(make_rlm_task(seed_offset + idx))
            elif ln == "dyads":
                items.append(make_dyad_task(seed_offset + 50_000 + idx))
            elif ln == "dg_gym" and dg_i < len(dg_pool):
                items.append(dg_pool[dg_i]); dg_i += 1
            elif ln == "goose_fillout" and g_i < len(g_pool):
                items.append(g_pool[g_i]); g_i += 1
            else:
                items.append(make_dyad_task(seed_offset + 90_000 + idx))

        # Minimal shim client for run_prime_rlm_episode when teacher is HTTP
        class _Shim:
            def chat(self, msgs, **kw):
                return call_connection_chat(
                    teacher, msgs,
                    max_tokens=kw.get("max_tokens", max_tokens),
                    temperature=kw.get("temperature", 0.5),
                    reasoning_effort=kw.get("reasoning_effort", reasoning_effort),
                    allow_paid=allow_paid,
                )

        write_lock = threading.Lock()
        conc = min(max(1, teacher.max_concurrency), 4 if teacher.provider == "prime" and teacher.is_free else teacher.max_concurrency)

        def _do(item: dict[str, Any]) -> None:
            if stop_ev.is_set():
                return
            try:
                if item["lane"] == "prime_rlm":
                    rec = run_prime_rlm_episode(
                        _Shim(), item, max_turns=4, max_tokens=min(max_tokens, 2048), reasoning_effort=reasoning_effort
                    )
                    teacher_out = "\n\n".join(tr["content"] for tr in rec["trace"] if tr.get("supervise") and tr.get("content"))
                    pt, ct = rec["prompt_tokens"], rec["completion_tokens"]
                else:
                    resp = call_connection_chat(
                        teacher,
                        [{"role": "system", "content": item["system"]}, {"role": "user", "content": item["prompt"]}],
                        max_tokens=max_tokens,
                        reasoning_effort=reasoning_effort,
                        allow_paid=allow_paid,
                    )
                    u = resp.get("usage") or {}
                    pt, ct = int(u.get("prompt_tokens") or 0), int(u.get("completion_tokens") or 0)
                    msg = (resp.get("choices") or [{}])[0].get("message") or {}
                    teacher_out = str(msg.get("content") or "").strip()
                    rec = {
                        "root_id": item["root_id"],
                        "lane": item["lane"],
                        "family": item.get("family", ""),
                        "prompt": item["prompt"],
                        "system": item.get("system", ""),
                        "reasoning": str(msg.get("reasoning") or "").strip(),
                        "content": teacher_out,
                        "prompt_tokens": pt,
                        "completion_tokens": ct,
                        "total_tokens": pt + ct,
                    }

                relay_tok = 0
                if relay is not None and teacher_out and not stop_ev.is_set():
                    r_prompt = (
                        "You are a compact relay distiller preparing a crisp, verified SFT trace for a 1B student model. "
                        "Condense the teacher response below while keeping exact tool calls, verification assertions, "
                        "error-recovery steps, and abstention rules intact. Remove fluff.\n\n"
                        f"TASK:\n{item['prompt'][:1500]}\n\nTEACHER TRACE:\n{teacher_out[:4500]}"
                    )
                    r_resp = call_connection_chat(
                        relay,
                        [{"role": "user", "content": r_prompt}],
                        max_tokens=min(1024, max_tokens),
                        allow_paid=allow_paid,
                    )
                    ru = r_resp.get("usage") or {}
                    relay_tok = int(ru.get("prompt_tokens") or 0) + int(ru.get("completion_tokens") or 0)
                    r_msg = (r_resp.get("choices") or [{}])[0].get("message") or {}
                    rec["relay_model"] = relay.model_id
                    rec["relay_content"] = str(r_msg.get("content") or "").strip()
                    rec["relay_tokens"] = relay_tok

                rec["teacher_model"] = teacher.model_id
                rec["student_target"] = self._jobs[jid]["student_target"]
                rec["created_utc"] = _utc_now()

                with write_lock:
                    with out_p.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(rec, separators=(",", ":"), ensure_ascii=False) + "\n")
                    j = self._jobs[jid]
                    j["completed"] += 1
                    j["total_tokens"] += pt + ct + relay_tok
                    j["completion_tokens"] += ct
                    j["relay_tokens"] += relay_tok
                    j["updated_utc"] = _utc_now()
                    self._save_job(j)
            except SafetyBlockedError as exc:
                with write_lock:
                    j = self._jobs[jid]
                    j["blocked"] += 1
                    j["last_error"] = str(exc)[:180]
                    j["updated_utc"] = _utc_now()
                    self._save_job(j)
            except Exception as exc:
                with write_lock:
                    j = self._jobs[jid]
                    j["errors"] += 1
                    j["last_error"] = str(exc)[:180]
                    j["updated_utc"] = _utc_now()
                    self._save_job(j)

        try:
            with ThreadPoolExecutor(max_workers=conc) as ex:
                list(ex.map(_do, items))
            status = "stopped" if stop_ev.is_set() else "completed"
        except Exception as exc:
            status = "failed"
            with self._lock:
                self._jobs[jid]["last_error"] = str(exc)[:200]
        with self._lock:
            j = self._jobs[jid]
            j["status"] = status
            j["updated_utc"] = _utc_now()
            self._save_job(j)

    def sample_rows(self, source: str = "prime_daemon", limit: int = 8) -> list[dict[str, Any]]:
        files: list[Path] = []
        if source == "prime_daemon":
            files = sorted((self.prime_extract_dir / "shards").glob("*.jsonl"), reverse=True)
        elif source in self._jobs:
            p = Path(self._jobs[source]["out_jsonl"])
            files = [p] if p.exists() else []
        rows: list[dict[str, Any]] = []
        for fp in files:
            try:
                lines = [l for l in fp.read_text(encoding="utf-8", errors="replace").splitlines() if l.strip()]
                for ln in reversed(lines[-limit:]):
                    d = json.loads(ln)
                    preview = d.get("relay_content") or d.get("content") or (d.get("trace", [{}])[-1].get("content", "") if d.get("trace") else "")
                    rows.append({
                        "root_id": d.get("root_id"),
                        "lane": d.get("lane"),
                        "family": d.get("family"),
                        "total_tokens": d.get("total_tokens", 0),
                        "completion_tokens": d.get("completion_tokens", 0),
                        "reasoning_tokens": d.get("reasoning_tokens", 0),
                        "verified": d.get("verified"),
                        "preview": str(preview)[:400],
                    })
                    if len(rows) >= limit:
                        return rows
            except Exception:
                continue
        return rows

    def export_student_pack(
        self,
        *,
        source: str = "prime_daemon",
        student_target: str = "aleph-a-1b",
        max_seq_len: int = 2048,
        limit_rows: int = 5000,
        max_recovery_calls: int = 3,
        qc_judge_conn_id: str = "",
        min_realism: int = 3,
    ) -> dict[str, Any]:
        """Gate, dedup, scrub, and export verified traces into a student-ready ChatML pack."""
        if source == "prime_daemon":
            files = sorted((self.prime_extract_dir / "shards").glob("*.jsonl"))
        elif source in self._jobs:
            files = [Path(self._jobs[source]["out_jsonl"])]
        else:
            raise ValueError(f"Unknown export source: {source}")

        tok = None
        if CHATML_TOK_DIR.exists():
            try:
                from transformers import AutoTokenizer
                tok = AutoTokenizer.from_pretrained(str(CHATML_TOK_DIR))
            except Exception:
                tok = None

        eid = f"pack_{student_target}_{datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%d_%H%M%S')}"
        edir = self.exports_dir / eid
        edir.mkdir(parents=True, exist_ok=True)
        out_p = edir / "student_pack.jsonl"

        seen: set[str] = set()
        kept = 0
        dropped = Counter()
        tot_tok = tot_sup = 0
        by_lane = Counter()

        with out_p.open("w", encoding="utf-8") as out_fh:
            for fp in files:
                if not fp.exists():
                    continue
                with fp.open("r", encoding="utf-8", errors="replace") as fh:
                    for ln in fh:
                        if kept >= limit_rows:
                            break
                        if not ln.strip():
                            continue
                        try:
                            r = json.loads(ln)
                        except Exception:
                            dropped["bad_json"] += 1
                            continue
                        rid = str(r.get("root_id") or "")
                        if not rid or rid in seen:
                            dropped["duplicate"] += 1
                            continue
                        prompt = sanitize_for_api(str(r.get("prompt") or ""))
                        sys_txt = sanitize_for_api(str(r.get("system") or "You are a careful read-only DataGoblin assistant."))
                        # Prefer relay-distilled output if present
                        if r.get("relay_content"):
                            asst = str(r["relay_content"]).strip()
                        elif r.get("trace"):
                            sup_parts = [str(t.get("content") or "").strip() for t in r["trace"] if t.get("supervise") and t.get("content")]
                            asst = "\n\n".join(sup_parts).strip()
                        else:
                            asst = str(r.get("content") or "").strip()
                        if _CRED_RE.search(prompt) or _CRED_RE.search(asst) or _PII_RE.search(prompt) or _EXPLOIT_RE.search(prompt):
                            dropped["safety_gate"] += 1
                            continue
                        if not asst or len(asst) < 20:
                            dropped["empty_output"] += 1
                            continue
                        if BAD_DOUBLE_TC_RX.search(asst):
                            dropped["double_wrapped_tool_call"] += 1
                            continue
                        if BAD_PY_DICT_RX.search(asst):
                            dropped["py_dict_repr_args"] += 1
                            continue
                        if BAD_PATH_RX.search(prompt) or BAD_PATH_RX.search(asst):
                            dropped["local_path_leak"] += 1
                            continue
                        if max_recovery_calls > 0 and _count_recovery_calls(r) > max_recovery_calls:
                            dropped["exceeded_max_recovery_calls"] += 1
                            continue
                        if qc_judge_conn_id:
                            jv = _run_qc_judge(self.registry, qc_judge_conn_id, prompt, asst)
                            if jv is not None and (not jv.get("pass", True) or int(jv.get("realism", 5)) < min_realism):
                                dropped["qc_judge_rejected"] += 1
                                continue

                        if tok is not None:
                            ids: list[int] = [tok.bos_token_id] if tok.bos_token_id is not None else []
                            msk: list[int] = [0] * len(ids)
                            for role, txt, sup in (("system", sys_txt, False), ("user", prompt, False), ("assistant", asst, True)):
                                p_i = tok.encode(f"<|im_start|>{role}\n", add_special_tokens=False)
                                c_i = tok.encode(txt, add_special_tokens=False)
                                s_i = tok.encode("<|im_end|>\n", add_special_tokens=False)
                                ids.extend(p_i); msk.extend([0] * len(p_i))
                                ids.extend(c_i); msk.extend([1 if sup else 0] * len(c_i))
                                ids.extend(s_i); msk.extend([1 if sup else 0] * len(s_i))
                            if len(ids) > max_seq_len:
                                dropped["over_max_seq_len"] += 1
                                continue
                            row_out = {
                                "root_id": rid, "source": f"gdk_{source}", "family": r.get("family", r.get("lane", "")),
                                "n_tokens": len(ids), "n_sup": sum(msk), "n_masked": len(ids) - sum(msk),
                                "input_ids": ids, "loss_mask": msk,
                            }
                            tot_tok += len(ids)
                            tot_sup += sum(msk)
                        else:
                            row_out = {
                                "root_id": rid, "source": f"gdk_{source}", "lane": r.get("lane", ""),
                                "messages": [{"role": "system", "content": sys_txt}, {"role": "user", "content": prompt}, {"role": "assistant", "content": asst}],
                            }
                        out_fh.write(json.dumps(row_out, separators=(",", ":"), ensure_ascii=False) + "\n")
                        seen.add(rid)
                        by_lane[str(r.get("lane") or "unknown")] += 1
                        kept += 1

        manifest = {
            "export_id": eid,
            "created_utc": _utc_now(),
            "source": source,
            "student_target": student_target,
            "tokenized_chatml": tok is not None,
            "max_seq_len": max_seq_len,
            "out_file": str(out_p),
            "bytes": out_p.stat().st_size,
            "sha256": _sha256_file(out_p),
            "kept_rows": kept,
            "total_tokens": tot_tok,
            "total_sup_tokens": tot_sup,
            "by_lane": dict(by_lane),
            "dropped": dict(dropped),
        }
        (edir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return manifest
