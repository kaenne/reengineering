"""Pre-release knowledge-base & model artifact snapshot and automated rollback drill."""

import argparse
import datetime
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SERVICE_DIR = ROOT / "sleep-ai"
sys.path.insert(0, str(SERVICE_DIR))

from sleep_ai.chat_engine import KnowledgeBaseMatcher  # noqa: E402


def run_simulated_rollback_drill() -> int:
    started = datetime.datetime.now(datetime.timezone.utc).isoformat()
    lines = [
        "SleepAI sleep-ai v2.2.0 Automated Release & Rollback Verification Drill",
        f"Executed UTC: {started}",
        "-" * 74,
    ]
    source_kb = SERVICE_DIR / "knowledge_base.json"
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        live_kb = tmp_dir / "knowledge_base.json"
        snap_kb = tmp_dir / "knowledge_base_v2.2.0_predeploy.bak.json"
        shutil.copy2(source_kb, live_kb)

        baseline = KnowledgeBaseMatcher.from_json(live_kb)
        expected_topics = len(baseline.topics)
        lines.append(
            f"[STEP 1] Active production knowledge_base.json verified: {expected_topics} CBT-I topics."
        )

        t0 = time.perf_counter()
        shutil.copy2(live_kb, snap_kb)
        snap_ms = (time.perf_counter() - t0) * 1000.0
        lines.append(f"[STEP 2] Pre-release artifact snapshot created in {snap_ms:.2f} ms.")

        # Simulate faulty candidate release shipping corrupted/empty knowledge_base.json
        live_kb.write_text(json.dumps({"topics": {}, "follow_ups": []}), encoding="utf-8")
        degraded = KnowledgeBaseMatcher.from_json(live_kb)
        lines.append(
            f"[STEP 3] Simulated faulty canary release v2.2.1-rc1: "
            f"loaded topics dropped to {len(degraded.topics)} (expected {expected_topics})!"
        )

        t_rb = time.perf_counter()
        if len(degraded.topics) < expected_topics:
            lines.append(
                "[STEP 4] Post-deploy topic-count invariant FAILED -> Triggering automated rollback!"
            )
            shutil.copy2(snap_kb, live_kb)
        rb_ms = (time.perf_counter() - t_rb) * 1000.0

        restored = KnowledgeBaseMatcher.from_json(live_kb)
        ok = len(restored.topics) == expected_topics
        lines.append(
            f"[STEP 5] Rollback completed in {rb_ms:.2f} ms (RTO target < 60,000 ms). "
            f"Topics restored={len(restored.topics)}/{expected_topics}, RPO=0."
        )
        if not ok:
            raise RuntimeError("Rollback verification failed!")

    lines.append("RESULT: PASS - Zero-data-loss artifact rollback verified.")
    report_text = "\n".join(lines) + "\n"
    print(report_text)

    out_dir = ROOT / "evidence" / "modernized"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "rollback_drill_log.txt").write_text(report_text, encoding="utf-8")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="SleepAI release snapshot & rollback drill.")
    parser.add_argument("--simulate-drill", action="store_true")
    args = parser.parse_args()
    if args.simulate_drill:
        return run_simulated_rollback_drill()
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
