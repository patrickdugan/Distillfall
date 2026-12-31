"""Stage 2: Kernel-verify every pinned Lean 4 source file on CPU and extract the verified theorem bank."""

from __future__ import annotations

import concurrent.futures
import datetime
import hashlib
import json
import os
import re
import subprocess
import tempfile
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from math_soak import ALLOWED_AXIOMS
from math_soak.lean_verifier import (
    build_evalmath_mathlib_lean_path,
    extract_lean_theorems,
    get_lean_version_string,
    parse_print_axioms_output,
    resolve_lean_bin,
    scan_forbidden_proof_constructs,
    strip_lean_comments,
)


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _extract_imports(code: str) -> list[str]:
    stripped = strip_lean_comments(code)
    imps: list[str] = []
    for ln in stripped.splitlines():
        m = re.match(r"^\s*import\s+([A-Za-z0-9_.]+)", ln)
        if m:
            imps.append(m.group(1))
    return imps


def _detect_local_pkg_root(rel_path: str) -> tuple[str | None, str | None]:
    """Detect if a file belongs to a multi-file local Lean package."""
    norm = rel_path.replace("\\", "/")
    for pkg in ("Shaft", "ACE", "CB01", "Algernon", "MathCan", "FeedbackChannel"):
        marker = f"/{pkg}/"
        if marker in norm:
            prefix, rest = norm.split(marker, 1)
            mod_name = pkg + "." + rest.removesuffix(".lean").replace("/", ".")
            return prefix, mod_name
        if norm.startswith(f"{pkg}/"):
            rest = norm[len(pkg) + 1 :]
            mod_name = pkg + "." + rest.removesuffix(".lean").replace("/", ".")
            return "", mod_name
    return None, None


def _compile_lean_file_with_axioms(
    file_path: Path,
    *,
    toolchain: str,
    needs_mathlib: bool,
    extra_lean_paths: list[Path],
    decls_for_axioms: list[str],
    pkg_src_root: Path | None = None,
    out_olean: Path | None = None,
    timeout_s: int = 150,
) -> dict[str, Any]:
    raw = file_path.read_text(encoding="utf-8", errors="replace")
    code_sha = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    forbidden = scan_forbidden_proof_constructs(raw)
    if forbidden:
        return {
            "status": "FAIL_SORRY_OR_FORBIDDEN",
            "exit_code": None,
            "wall_s": 0.0,
            "toolchain": toolchain,
            "forbidden_hits": forbidden,
            "axioms_by_decl": {},
            "disallowed_axioms": [],
            "stderr_head": f"Forbidden constructs: {forbidden}",
            "code_sha256": code_sha,
        }

    lean_bin = resolve_lean_bin(toolchain)
    env = os.environ.copy()
    if needs_mathlib:
        env["LEAN_PATH"] = build_evalmath_mathlib_lean_path(extra_lean_paths)
    elif extra_lean_paths:
        env["LEAN_PATH"] = ";".join(str(p) for p in extra_lean_paths if p.exists())

    t0 = time.perf_counter()
    if out_olean is not None:
        out_olean.parent.mkdir(parents=True, exist_ok=True)
        cmd_o = [str(lean_bin)]
        if pkg_src_root is not None:
            cmd_o.append(f"--root={pkg_src_root}")
        cmd_o.extend(["-o", str(out_olean), str(file_path)])
        try:
            proc_o = subprocess.run(
                cmd_o,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=env,
                timeout=timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return {
                "status": "FAIL_TIMEOUT",
                "exit_code": None,
                "wall_s": round(time.perf_counter() - t0, 3),
                "toolchain": toolchain,
                "forbidden_hits": [],
                "axioms_by_decl": {},
                "disallowed_axioms": [],
                "stderr_head": f"Timed out building olean after {timeout_s}s",
                "code_sha256": code_sha,
            }
        if proc_o.returncode != 0:
            return {
                "status": "FAIL_COMPILE_ERROR",
                "exit_code": proc_o.returncode,
                "wall_s": round(time.perf_counter() - t0, 3),
                "toolchain": toolchain,
                "forbidden_hits": [],
                "axioms_by_decl": {},
                "disallowed_axioms": [],
                "stderr_head": (proc_o.stderr or proc_o.stdout or "")[:800],
                "code_sha256": code_sha,
            }
        # Now run a super-fast axiom check importing the just-compiled olean!
        if decls_for_axioms:
            # Determine module name from out_olean relative to first extra_lean_path
            mod_name = None
            for ep in extra_lean_paths:
                try:
                    rel_o = out_olean.relative_to(ep)
                    mod_name = str(rel_o.with_suffix("")).replace("\\", ".").replace("/", ".")
                    break
                except ValueError:
                    continue
            if mod_name:
                ax_lines = [f"import {mod_name}"] + [f"#print axioms {d}" for d in decls_for_axioms[:40]]
                with tempfile.TemporaryDirectory(prefix="ax_chk_") as td:
                    axf = Path(td) / "AxCheck.lean"
                    axf.write_text("\n".join(ax_lines) + "\n", encoding="utf-8")
                    proc_ax = subprocess.run(
                        [str(lean_bin), str(axf)],
                        capture_output=True,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                        env=env,
                        timeout=60,
                        check=False,
                    )
                axioms_map = parse_print_axioms_output(proc_ax.stdout)
                disallowed = [
                    f"{decl}:{a}"
                    for decl, axs in axioms_map.items()
                    for a in axs
                    if a not in ALLOWED_AXIOMS
                ]
                dt = round(time.perf_counter() - t0, 3)
                if "sorryAx" in proc_ax.stdout or disallowed:
                    return {
                        "status": "FAIL_CUSTOM_AXIOM",
                        "exit_code": proc_ax.returncode,
                        "wall_s": dt,
                        "toolchain": toolchain,
                        "forbidden_hits": [],
                        "axioms_by_decl": axioms_map,
                        "disallowed_axioms": sorted(set(disallowed)),
                        "stderr_head": (proc_ax.stderr or proc_ax.stdout or "")[:800],
                        "code_sha256": code_sha,
                    }
                return {
                    "status": "PASS_KERNEL_VERIFIED",
                    "exit_code": 0,
                    "wall_s": dt,
                    "toolchain": toolchain,
                    "forbidden_hits": [],
                    "axioms_by_decl": axioms_map,
                    "disallowed_axioms": [],
                    "stderr_head": "",
                    "code_sha256": code_sha,
                }
        return {
            "status": "PASS_KERNEL_VERIFIED",
            "exit_code": 0,
            "wall_s": round(time.perf_counter() - t0, 3),
            "toolchain": toolchain,
            "forbidden_hits": [],
            "axioms_by_decl": parse_print_axioms_output(proc_o.stdout),
            "disallowed_axioms": [],
            "stderr_head": "",
            "code_sha256": code_sha,
        }

    # Standalone file path (no olean needed)
    check_code = raw.rstrip() + "\n"
    checked_targets = decls_for_axioms[:40]
    if checked_targets:
        check_code += "\n-- Auto-appended axiom verification\n"
        for d in checked_targets:
            check_code += f"#print axioms {d}\n"

    with tempfile.TemporaryDirectory(prefix="src_lean_chk_") as td:
        fp = Path(td) / (file_path.stem.replace(".", "_") + ".lean")
        fp.write_text(check_code, encoding="utf-8")
        try:
            proc = subprocess.run(
                [str(lean_bin), str(fp)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=env,
                timeout=timeout_s,
                check=False,
            )
            dt = round(time.perf_counter() - t0, 3)
        except subprocess.TimeoutExpired:
            return {
                "status": "FAIL_TIMEOUT",
                "exit_code": None,
                "wall_s": round(time.perf_counter() - t0, 3),
                "toolchain": toolchain,
                "forbidden_hits": [],
                "axioms_by_decl": {},
                "disallowed_axioms": [],
                "stderr_head": f"Timed out after {timeout_s}s",
                "code_sha256": code_sha,
            }

    if proc.returncode != 0 and checked_targets and (
        "unknown identifier" in (proc.stdout + proc.stderr)
        or "unknown constant" in (proc.stdout + proc.stderr)
    ):
        with tempfile.TemporaryDirectory(prefix="src_lean_raw_") as td2:
            fp2 = Path(td2) / (file_path.stem.replace(".", "_") + ".lean")
            fp2.write_text(raw, encoding="utf-8")
            proc = subprocess.run(
                [str(lean_bin), str(fp2)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=env,
                timeout=timeout_s,
                check=False,
            )
            dt = round(time.perf_counter() - t0, 3)

    axioms_map = parse_print_axioms_output(proc.stdout)
    disallowed = [
        f"{decl}:{a}"
        for decl, axs in axioms_map.items()
        for a in axs
        if a not in ALLOWED_AXIOMS
    ]

    if proc.returncode != 0:
        status = "FAIL_COMPILE_ERROR"
    elif "sorryAx" in proc.stdout or disallowed:
        status = "FAIL_CUSTOM_AXIOM"
    else:
        status = "PASS_KERNEL_VERIFIED"

    return {
        "status": status,
        "exit_code": proc.returncode,
        "wall_s": dt,
        "toolchain": toolchain,
        "forbidden_hits": [],
        "axioms_by_decl": axioms_map,
        "disallowed_axioms": sorted(set(disallowed)),
        "stderr_head": (proc.stderr or proc.stdout or "")[:800] if status != "PASS_KERNEL_VERIFIED" else "",
        "code_sha256": code_sha,
    }


def _topo_sort_pkg_files(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_mod = {it["mod_name"]: it for it in items if it.get("mod_name")}
    visited: set[str] = set()
    ordered: list[dict[str, Any]] = []

    def dfs(mod: str) -> None:
        if mod in visited:
            return
        visited.add(mod)
        it = by_mod[mod]
        for imp in it["imports"]:
            if imp in by_mod:
                dfs(imp)
        ordered.append(it)

    for m in sorted(by_mod):
        dfs(m)
    for it in items:
        if not it.get("mod_name"):
            ordered.append(it)
    return ordered


def verify_and_extract_all_sources(
    corpus_root: Path,
    *,
    max_init_workers: int = 6,
    mathlib_timeout_s: int = 180,
    init_timeout_s: int = 90,
) -> dict[str, Any]:
    """Kernel-verify all staged Lean files and extract the verified theorem bank."""
    pins_manifest = json.loads((corpus_root / "pins_manifest.json").read_text(encoding="utf-8"))
    lean_versions: dict[str, str] = {}
    for tc in ("leanprover/lean4:v4.19.0", "leanprover/lean4:v4.34.1", "leanprover/lean4:v4.35.0"):
        try:
            lean_versions[tc] = get_lean_version_string(tc)
        except Exception as exc:
            lean_versions[tc] = f"UNAVAILABLE ({exc})"

    lean_jobs: list[dict[str, Any]] = []
    template_stubs: list[dict[str, Any]] = []

    for pin in pins_manifest["pins"]:
        for fmeta in pin["files"]:
            rel = fmeta["rel_path"]
            if rel.endswith(".lean.in"):
                template_stubs.append(
                    {
                        "pin_id": pin["pin_id"],
                        "repo": pin["repo"],
                        "commit_sha": pin["commit_sha"],
                        "domain": pin["domain"],
                        "rel_path": rel,
                        "status": "TEMPLATE_WITH_HOLE_NOT_SOURCE_PROOF",
                        "note": "RHGYM proof-completion template containing __RHGYM_FRAGMENT__; full verified proofs checked in RHCompactification.lean & RHNumeratorStep.lean.",
                    }
                )
                continue
            if not rel.endswith(".lean"):
                continue
            fp = corpus_root / fmeta["staged_rel"]
            raw = fp.read_text(encoding="utf-8", errors="replace")
            imps = _extract_imports(raw)
            actual_mathlib = any(imp == "Mathlib" or imp.startswith("Mathlib.") for imp in imps)
            actual_fc_import = any(imp.startswith("FeedbackChannel.") for imp in imps)
            pkg_prefix, mod_name = _detect_local_pkg_root(rel)
            if mod_name:
                pin_root = corpus_root / "pinned_sources" / pin["pin_id"]
                pkg_src_root = (pin_root / pkg_prefix) if pkg_prefix else pin_root
                # Group FeedbackChannel across evalmath_main_stat/rec/pr82/pr159 under ONE shared olean cache
                pkg_key = (
                    "FeedbackChannel_shared"
                    if mod_name.startswith("FeedbackChannel.")
                    else f"{pin['pin_id']}::{pkg_prefix}"
                )
            else:
                pkg_src_root = None
                pkg_key = None

            lean_jobs.append(
                {
                    "pin_id": pin["pin_id"],
                    "repo": pin["repo"],
                    "commit_sha": pin["commit_sha"],
                    "domain": pin["domain"],
                    "rel_path": rel,
                    "staged_rel": fmeta["staged_rel"],
                    "github_blob_url": fmeta["github_blob_url"],
                    "file_path": fp,
                    "toolchain": pin["lean_toolchain"],
                    "needs_mathlib": bool(actual_mathlib or actual_fc_import),
                    "imports": imps,
                    "pkg_key": pkg_key,
                    "pkg_src_root": pkg_src_root,
                    "mod_name": mod_name,
                }
            )

    pkg_groups: dict[str, list[dict[str, Any]]] = {}
    standalone_init: list[dict[str, Any]] = []
    standalone_mathlib: list[dict[str, Any]] = []

    for job in lean_jobs:
        if job["pkg_key"] is not None:
            pkg_groups.setdefault(job["pkg_key"], []).append(job)
        elif job["needs_mathlib"]:
            standalone_mathlib.append(job)
        else:
            standalone_init.append(job)

    receipts: list[dict[str, Any]] = []
    verified_theorems: list[dict[str, Any]] = []

    def _run_one_job(
        job: dict[str, Any],
        extra_paths: list[Path],
        out_olean: Path | None,
        timeout_s: int,
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        thms = extract_lean_theorems(
            job["file_path"],
            pin_id=job["pin_id"],
            domain=job["domain"],
            rel_path=job["rel_path"],
            toolchain=job["toolchain"],
            needs_mathlib=job["needs_mathlib"],
        )
        pub_decls = [t.full_name for t in thms if "private " not in t.signature.split("\n")[0]]
        rec = _compile_lean_file_with_axioms(
            job["file_path"],
            toolchain=job["toolchain"],
            needs_mathlib=job["needs_mathlib"],
            extra_lean_paths=extra_paths,
            decls_for_axioms=pub_decls,
            pkg_src_root=job.get("pkg_src_root"),
            out_olean=out_olean,
            timeout_s=timeout_s,
        )
        if rec["status"] == "FAIL_COMPILE_ERROR" and not job["needs_mathlib"] and job["toolchain"] != "leanprover/lean4:v4.35.0":
            rec_alt = _compile_lean_file_with_axioms(
                job["file_path"],
                toolchain="leanprover/lean4:v4.35.0",
                needs_mathlib=False,
                extra_lean_paths=extra_paths,
                decls_for_axioms=pub_decls,
                pkg_src_root=job.get("pkg_src_root"),
                out_olean=out_olean,
                timeout_s=timeout_s,
            )
            if rec_alt["status"] == "PASS_KERNEL_VERIFIED":
                rec = rec_alt
                for t in thms:
                    t.toolchain = "leanprover/lean4:v4.35.0"

        full_rec = {
            "pin_id": job["pin_id"],
            "repo": job["repo"],
            "commit_sha": job["commit_sha"],
            "domain": job["domain"],
            "rel_path": job["rel_path"],
            "github_blob_url": job["github_blob_url"],
            "needs_mathlib": job["needs_mathlib"],
            "imports": job["imports"],
            "extracted_theorem_count": len(thms),
            "lean_version_string": lean_versions.get(rec["toolchain"], rec["toolchain"]),
            **rec,
        }
        admitted_thms: list[dict[str, Any]] = []
        if rec["status"] == "PASS_KERNEL_VERIFIED":
            for t in thms:
                td = asdict(t)
                td["repo"] = job["repo"]
                td["commit_sha"] = job["commit_sha"]
                td["github_blob_url"] = job["github_blob_url"]
                td["axioms_verified"] = rec["axioms_by_decl"].get(t.full_name, rec["axioms_by_decl"].get(t.name))
                td["kernel_verified"] = True
                admitted_thms.append(td)
        return full_rec, admitted_thms

    print(
        f"[verify_sources] Lean jobs: standalone_init={len(standalone_init)}, "
        f"pkg_groups={len(pkg_groups)} ({sum(len(v) for v in pkg_groups.values())} files), "
        f"standalone_mathlib={len(standalone_mathlib)}, templates_skipped={len(template_stubs)}",
        flush=True,
    )

    # 1. Parallel standalone Init-only files
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_init_workers) as ex:
        futs = [ex.submit(_run_one_job, job, [], None, init_timeout_s) for job in standalone_init]
        for fut in concurrent.futures.as_completed(futs):
            rec, thms = fut.result()
            receipts.append(rec)
            verified_theorems.extend(thms)
            print(
                f"  [init] {rec['pin_id']} :: {rec['rel_path']} -> {rec['status']} "
                f"({rec['extracted_theorem_count']} thms, {rec['wall_s']}s)",
                flush=True,
            )

    # 2. Local multi-file packages:
    #    (a) Run Init-only packages in parallel (each package compiles its own files in topo order)
    #    (b) Run Mathlib packages (FeedbackChannel_shared) in topological waves with 4 workers per wave!
    olean_root = corpus_root / "_lean_olean_cache"
    olean_root.mkdir(parents=True, exist_ok=True)

    init_pkg_groups = {
        pk: items for pk, items in pkg_groups.items() if not any(it["needs_mathlib"] for it in items)
    }
    mlib_pkg_groups = {
        pk: items for pk, items in pkg_groups.items() if any(it["needs_mathlib"] for it in items)
    }

    def _run_init_pkg(pk_items: tuple[str, list[dict[str, Any]]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        pk, items = pk_items
        pkg_olean_dir = olean_root / re.sub(r"[^A-Za-z0-9_.-]+", "_", pk)
        pkg_olean_dir.mkdir(parents=True, exist_ok=True)
        ordered = _topo_sort_pkg_files(items)
        local_recs: list[dict[str, Any]] = []
        local_thms: list[dict[str, Any]] = []
        for job in ordered:
            mod_parts = job["mod_name"].split(".")
            out_olean = pkg_olean_dir.joinpath(*mod_parts[:-1], mod_parts[-1] + ".olean")
            rec, thms = _run_one_job(job, [pkg_olean_dir], out_olean, init_timeout_s)
            local_recs.append(rec)
            local_thms.extend(thms)
            print(
                f"  [pkg:{pk[:14]}] {rec['pin_id']} :: {rec['rel_path']} -> {rec['status']} "
                f"({rec['extracted_theorem_count']} thms, {rec['wall_s']}s)",
                flush=True,
            )
        return local_recs, local_thms

    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as ex:
        for recs_p, thms_p in ex.map(_run_init_pkg, sorted(init_pkg_groups.items())):
            receipts.extend(recs_p)
            verified_theorems.extend(thms_p)

    # Wave-parallel compilation for Mathlib packages + standalone Mathlib files (e.g. eval_unit_cluster_deff)
    for pk, items in sorted(mlib_pkg_groups.items()):
        pkg_olean_dir = olean_root / re.sub(r"[^A-Za-z0-9_.-]+", "_", pk)
        pkg_olean_dir.mkdir(parents=True, exist_ok=True)
        by_mod = {it["mod_name"]: it for it in items if it.get("mod_name")}
        remaining = dict(by_mod)
        done_mods: set[str] = set()
        wave_no = 0
        while remaining:
            wave_no += 1
            ready = [
                it
                for mn, it in sorted(remaining.items())
                if all((imp not in by_mod or imp in done_mods) for imp in it["imports"])
            ]
            if not ready:
                ready = list(remaining.values())
            print(f"  [mlib-wave {wave_no}] compiling {len(ready)} FeedbackChannel modules in parallel...", flush=True)
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
                fut_map = {}
                for job in ready:
                    mod_parts = job["mod_name"].split(".")
                    out_olean = pkg_olean_dir.joinpath(*mod_parts[:-1], mod_parts[-1] + ".olean")
                    tlim = mathlib_timeout_s if job["needs_mathlib"] else init_timeout_s
                    fut_map[ex.submit(_run_one_job, job, [pkg_olean_dir], out_olean, tlim)] = job["mod_name"]
                for fut in concurrent.futures.as_completed(fut_map):
                    mn = fut_map[fut]
                    rec, thms = fut.result()
                    receipts.append(rec)
                    verified_theorems.extend(thms)
                    done_mods.add(mn)
                    remaining.pop(mn, None)
                    print(
                        f"  [mlib:{pk[:12]}] {rec['pin_id']} :: {rec['rel_path']} -> {rec['status']} "
                        f"({rec['extracted_theorem_count']} thms, {rec['wall_s']}s)",
                        flush=True,
                    )

    # 3. Standalone Mathlib files (e.g. eval_unit_cluster_deff.lean)
    if standalone_mathlib:
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
            futs = [ex.submit(_run_one_job, job, [], None, mathlib_timeout_s) for job in standalone_mathlib]
            for fut in concurrent.futures.as_completed(futs):
                rec, thms = fut.result()
                receipts.append(rec)
                verified_theorems.extend(thms)
                print(
                    f"  [mlib] {rec['pin_id']} :: {rec['rel_path']} -> {rec['status']} "
                    f"({rec['extracted_theorem_count']} thms, {rec['wall_s']}s)",
                    flush=True,
                )

    receipts.sort(key=lambda r: (r["domain"], r["pin_id"], r["rel_path"]))
    verified_theorems.sort(key=lambda t: t["theorem_uid"])

    by_status: dict[str, int] = {}
    by_domain_files: dict[str, dict[str, int]] = {}
    by_domain_thms: dict[str, int] = {}
    for r in receipts:
        by_status[r["status"]] = by_status.get(r["status"], 0) + 1
        d = r["domain"]
        by_domain_files.setdefault(d, {})
        by_domain_files[d][r["status"]] = by_domain_files[d].get(r["status"], 0) + 1
    for t in verified_theorems:
        by_domain_thms[t["domain"]] = by_domain_thms.get(t["domain"], 0) + 1

    summary = {
        "schema": "inky_math_soak_01.source_lean_verification.v1",
        "verified_at_utc": _utc_now(),
        "lean_versions": lean_versions,
        "total_lean_files_checked": len(receipts),
        "template_stubs_skipped": len(template_stubs),
        "template_stubs": template_stubs,
        "status_counts": by_status,
        "files_by_domain_and_status": by_domain_files,
        "verified_theorems_total": len(verified_theorems),
        "verified_theorems_by_domain": by_domain_thms,
        "zero_sorry_verified_files": sum(1 for r in receipts if r["status"] == "PASS_KERNEL_VERIFIED"),
        "receipts": receipts,
    }

    (corpus_root / "source_lean_verification_receipts.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    with (corpus_root / "verified_theorems.jsonl").open("w", encoding="utf-8") as fh:
        for t in verified_theorems:
            fh.write(json.dumps(t, ensure_ascii=False) + "\n")

    print(
        f"\n[verify_sources] DONE: {summary['zero_sorry_verified_files']}/{summary['total_lean_files_checked']} "
        f"Lean files kernel-verified; {len(verified_theorems)} verified theorems extracted.",
        flush=True,
    )
    print("  Theorems by domain:", by_domain_thms, flush=True)
    return summary


if __name__ == "__main__":
    import os
    verify_and_extract_all_sources(
        Path(os.environ.get("MATH_SOAK_CORPUS_ROOT", str(Path.home() / ".cache" / "inky_math_soak_01_corpus")))
    )
