from __future__ import annotations

import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from dataflow import file_hash, stage_adapter, stage_data


class DataflowTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.src = self.root / "in"
        self.src.mkdir()
        self.out = self.root / "out"
        self.lock = self.root / "lock.json"

    def _lock(self, name: str, entries: list[dict]) -> str:
        self.lock.write_text(json.dumps({"schema": f"distillfall.{name}.v1", "entries": entries}))
        return file_hash(self.lock)

    def test_stage_only_approved_train_shard(self) -> None:
        first = self.src / "approved.jsonl"
        first.write_text('{"root_id":"synthetic"}\n')
        rows = [
            {"id": "approved", "file": first.name, "rights": "approved", "split": "train",
             "source_uri": "example:synthetic", "rights_ref": "fixture:rights",
             "review_ref": "fixture:review", "sha256": file_hash(first)},
            {"id": "fable-unreviewed", "rights": "pending", "split": "train", "file": "not-present.jsonl"},
            {"id": "audit", "rights": "approved", "split": "test", "file": "sealed.jsonl"},
        ]
        pin = self._lock("sources", rows)
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            stage_data(self.lock, "0" * 64, self.src, self.out)
        self.assertFalse(self.out.exists())
        r = stage_data(self.lock, pin, self.src, self.out)
        self.assertFalse(r["training_ready"])
        self.assertEqual([x["id"] for x in r["files"]], ["approved"])
        self.assertEqual({x["id"] for x in r["excluded"]}, {"fable-unreviewed", "audit"})
        self.assertEqual(file_hash(first), file_hash(self.out / first.name))

    def _adapter(self, *, tensor_name: str = "base.layer.lora_A.weight") -> dict:
        cfg = self.src / "adapter_config.json"
        cfg.write_text(json.dumps({"base_model_name_or_path": "example/DataOgre", "peft_type": "LORA"}))
        weight = self.src / "adapter_model.safetensors"
        header = json.dumps({
            tensor_name: {"dtype": "F16", "shape": [1, 1], "data_offsets": [0, 2]},
            "base.layer.lora_B.weight": {"dtype": "F16", "shape": [1, 1], "data_offsets": [2, 4]},
        }).encode()
        header += b" " * (-len(header) % 8)
        weight.write_bytes(len(header).to_bytes(8, "little") + header + b"\x00" * 4)
        return {
            "distribution": "approved",
            "rights_ref": "fixture:rights",
            "training_manifest_ref": "fixture:training",
            "base_model": "example/DataOgre",
            "base_revision": "a" * 40,
            "files": {p.name: file_hash(p) for p in (cfg, weight)},
        }

    def test_adapter_capsule_and_scope(self) -> None:
        row = self._adapter()
        pin = self._lock("adapter-release", [row])
        (self.src / "merged.gguf").write_bytes(b"not for Git")
        r = stage_adapter(self.lock, pin, self.src, self.out)
        self.assertFalse(r["runtime_load_verified"])
        self.assertEqual(r["base_revision"], "a" * 40)
        self.assertEqual({x.name for x in self.out.iterdir()},
                         {"adapter_config.json", "adapter_model.safetensors", "manifest.json"})

    def test_combined_weights_and_bad_revision_rejected(self) -> None:
        row = self._adapter(tensor_name="base.layer.weight")
        pin = self._lock("adapter-release", [row])
        with self.assertRaisesRegex(ValueError, "LoRA A/B"):
            stage_adapter(self.lock, pin, self.src, self.out)
        self.assertFalse(self.out.exists())
        row["base_revision"] = "main"
        pin = self._lock("adapter-release", [row])
        with self.assertRaisesRegex(ValueError, "full base model revision"):
            stage_adapter(self.lock, pin, self.src, self.out)

    def test_gguf_cannot_enter_an_adapter_lock(self) -> None:
        row = self._adapter()
        row["files"]["merged.gguf"] = hashlib.sha256(b"GGUF").hexdigest()
        pin = self._lock("adapter-release", [row])
        with self.assertRaisesRegex(ValueError, "only adapter_config"):
            stage_adapter(self.lock, pin, self.src, self.out)
        self.assertFalse(self.out.exists())
