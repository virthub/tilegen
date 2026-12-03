# src/tilegen/integrations/vllm_pspkv/export_knobs.py
#
# Export the zero-evolver's winning FA2 launcher knobs from a campaign KB
# so the fork's TILEGEN_PSPKV backend can serve the evolved kernel:
#   python -m tilegen.integrations.vllm_pspkv.export_knobs --kb /tmp/kb
# prints:  export TILEGEN_FLASH_KNOBS="64:32:4"
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kb", default="conf/kb")
    ap.add_argument("--kb-mode", action="store_true",
                    help="print the TILEGEN_FLASH_KB form (the backend "
                         "re-reads the newest winner automatically)")
    args = ap.parse_args()
    meta = Path(args.kb) / "meta"
    records = sorted(meta.glob("campaign_*.json"))
    if not records:
        print("no campaign records in the knowledge store", file=sys.stderr)
        return 1
    record = json.loads(records[-1].read_text(encoding="utf-8"))
    best = record.get("best_knobs") or record.get("winner_knobs")
    if not best:
        ledger_path = meta / "ledger.json"
        if ledger_path.exists():
            ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
            for entry in reversed(ledger):
                cand = (entry.get("fitness") or {}).get("best_candidate")
                if cand:
                    topo = cand.get("vtm_ir", {}).get("topology", {})
                    knobs = topo.get("knobs") or {}
                    if knobs:
                        best = knobs
                        break
    if not best:
        print("no winning knobs recorded (no promotion this campaign)",
              file=sys.stderr)
        return 1
    tile_m = int(best.get("tile_m", 64))
    tile_n = int(best.get("tile_n", 64))
    stages = int(best.get("pipeline_stages", 2))
    if args.kb_mode:
        print(f'export TILEGEN_FLASH_KB="{args.kb}"')
    else:
        print(f'export TILEGEN_FLASH_KNOBS="{tile_m}:{tile_n}:{stages}"')
    return 0


if __name__ == "__main__":
    sys.exit(main())
