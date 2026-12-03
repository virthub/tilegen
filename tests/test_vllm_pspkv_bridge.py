# tests/test_vllm_pspkv_bridge.py
#
# The vllm-pspkv bridge: knob resolution (env override, KB-direct mode,
# ledger walkback).  Runs only where vllm is importable (the fork env);
# skipped elsewhere.
import json
import os

import pytest

vllm = pytest.importorskip("vllm")

import tilegen.integrations.vllm_pspkv.attention_backend as ab  # noqa: E402


def _ledger_entry(tile_m, tile_n, stages):
    return {
        "fitness": {"best_candidate": {
            "vtm_ir": {"topology": {"knobs": {
                "tile_m": tile_m, "tile_n": tile_n,
                "pipeline_stages": stages}}}},
        },
        "policy": {}, "notes": [],
    }


class TestFlashKnobResolution:
    def test_env_override_parses(self, monkeypatch):
        monkeypatch.setenv("TILEGEN_FLASH_KNOBS", "64:32:4")
        monkeypatch.delenv("TILEGEN_FLASH_KB", raising=False)
        ab._kb_knobs_cache.clear()
        assert ab._flash_knobs() == (64, 32, 4)

    def test_invalid_env_falls_back(self, monkeypatch):
        monkeypatch.setenv("TILEGEN_FLASH_KNOBS", "not-knobs")
        monkeypatch.delenv("TILEGEN_FLASH_KB", raising=False)
        ab._kb_knobs_cache.clear()
        assert ab._flash_knobs() is None

    def test_kb_mode_reads_the_ledger(self, tmp_path, monkeypatch):
        meta = tmp_path / "meta"
        meta.mkdir()
        (meta / "campaign_1.json").write_text(json.dumps({}))
        (meta / "ledger.json").write_text(
            json.dumps([_ledger_entry(128, 128, 2)]))
        monkeypatch.delenv("TILEGEN_FLASH_KNOBS", raising=False)
        monkeypatch.setenv("TILEGEN_FLASH_KB", str(tmp_path))
        ab._kb_knobs_cache.clear()
        assert ab._flash_knobs() == (128, 128, 2)
        # The mtime cache returns the same result without re-reading.
        assert ab._flash_knobs() == (128, 128, 2)
