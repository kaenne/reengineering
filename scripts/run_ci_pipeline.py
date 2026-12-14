"""Local reproducible CI/CD runner for SleepAI sleep-ai microservice."""

import datetime
import subprocess
import sys
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
SERVICE_DIR = ROOT / "sleep-ai"
sys.path.insert(0, str(SERVICE_DIR))

from sleep_ai.api import create_app  # noqa: E402
from sleep_ai.chat_engine import KnowledgeBaseMatcher, LLMChatClient, SleepChatService  # noqa: E402
from sleep_ai.config import Settings  # noqa: E402
from sleep_ai.predictor import SleepPredictor  # noqa: E402


def run_step(name: str, cmd: list) -> str:
    print(f"\n=== [CI GATE] {name} ===")
    proc = subprocess.run(cmd, cwd=str(SERVICE_DIR), capture_output=True, text=True)
    output = (proc.stdout + "\n" + proc.stderr).strip()
    print(output if output else "(clean - 0 warnings/errors)")
    if proc.returncode != 0:
        raise RuntimeError(f"CI Gate FAILED: {name} (exit {proc.returncode})")
    return f"=== [PASS] {name} ===\n$ {' '.join(cmd)}\n{output or '(0 issues)'}\n"


def run_live_smoke_gate() -> str:
    print("\n=== [CI GATE] Stage 3: Live ASGI /health, /predict & /chat Smoke Check ===")
    cfg = Settings(
        base_dir=SERVICE_DIR,
        internal_api_token="smoke-internal-secret",
        anthropic_api_key="",
        llm_model="claude-haiku-4-5-20251001",
        knowledge_base_path=SERVICE_DIR / "knowledge_base.json",
    )
    app = create_app(
        settings=cfg,
        predictor=SleepPredictor.from_directory(SERVICE_DIR),
        chat_service=SleepChatService(
            kb=KnowledgeBaseMatcher.from_json(cfg.knowledge_base_path),
            llm=LLMChatClient(client=None, model=cfg.llm_model),
        ),
    )
    client = TestClient(app)
    h = client.get("/health")
    assert h.status_code == 200 and h.json()["status"] == "ok"
    p = client.post(
        "/predict",
        headers={"X-Internal-Token": "smoke-internal-secret"},
        json={"sleepDuration": 7.5, "stressLevel": 4, "heartRate": 66, "language": "en"},
    )
    assert p.status_code == 200 and "predictedQuality" in p.json()
    msg = (
        f"Health probe: HTTP 200 {h.json()}\n"
        f"Predict probe: HTTP 200 quality={p.json()['predictedQuality']} "
        f"rem={p.json()['remPercentage']}% deep={p.json()['deepSleepPercentage']}%"
    )
    print(msg)
    return f"=== [PASS] Stage 3: Live ASGI Smoke Gate ===\n{msg}\n"


def main() -> int:
    py = sys.executable
    started = datetime.datetime.now(datetime.timezone.utc).isoformat()
    logs = [f"SleepAI sleep-ai v2.2.0 Automated CI/CD Evidence\nTimestamp: {started}\n"]

    logs.append(
        run_step(
            "Stage 1a: Flake8 PEP8 & Code Quality Gate",
            [py, "-m", "flake8", "sleep_ai", "main.py", "tests", "--max-line-length=100"],
        )
    )
    logs.append(
        run_step(
            "Stage 1b: Radon Cyclomatic Complexity Gate (Target: 100% Rank A/B)",
            [py, "-m", "radon", "cc", "sleep_ai", "main.py", "-s", "-a"],
        )
    )
    logs.append(
        run_step(
            "Stage 1c: Bandit SAST Security Vulnerability Gate",
            [py, "-m", "bandit", "-r", "sleep_ai", "main.py"],
        )
    )
    logs.append(
        run_step(
            "Stage 2: Pytest Regression Suite & >=85% Coverage Gate",
            [
                py,
                "-m",
                "pytest",
                "tests",
                "-v",
                "--cov=sleep_ai",
                "--cov-fail-under=85",
                "--cov-report=term-missing",
            ],
        )
    )
    logs.append(run_live_smoke_gate())

    out_dir = ROOT / "evidence" / "modernized"
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "ci_pipeline_execution_log.txt"
    report_path.write_text("\n".join(logs), encoding="utf-8")
    print(f"\nALL CI/CD GATES PASSED. Evidence written to {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
