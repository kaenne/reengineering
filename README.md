# SleepAI (`sleep-ai` Microservice) — Technical Debt Management, Refactoring & Automated Testing (SFT7303)

**Course:** SFT7303 — Software Development Management and Reengineering (Master's Level)  
**Student:** Sayat Sartay  
**Selected Topic:** Topic 2 — *Technical Debt Management and Refactoring* (integrated with Automated Regression Testing & CI/CD Quality Gates)  
**Original Upstream System:** [github.com/kaenne/SleepAI_System](https://github.com/kaenne/SleepAI_System) (Spring Boot + FastAPI ML/LLM + React Native Expo)  
**Reengineering Submission Repository:** [github.com/kaenne/reengineering](https://github.com/kaenne/reengineering)

---

## 1. System Context & Problem Statement

**SleepAI** is a three-tier sleep analytics and AI coaching platform consisting of a Spring Boot backend (`sleep-backend`), a React Native Expo mobile app (`sleep-mobile`), and a Python FastAPI ML/LLM microservice (`sleep-ai`).

Reverse engineering of the baseline `sleep-ai` service (`tag: v1.0.0-baseline`) uncovered four concrete technical-debt hotspots:
1. **Monolithic Coupling (`sleep-ai/main.py`, 493 LOC):** FastAPI routing, `joblib.load()` of `.pkl` models at import time, SHAP explainability, localized RU/EN/KZ advice, RapidFuzz KB matching, and Anthropic Claude API calls all resided in a single file.
2. **Complexity Hotspots & Real Logic Bug:** Four functions exceeded Radon Rank B (`generate_message` CC=14, `find_matching_topics` CC=14, `predict_sleep_quality` CC=12, `_llm_reply` CC=12), and `if data.exerciseFrequency and data.exerciseFrequency < 2:` silently skipped workout advice when `exerciseFrequency == 0.0`.
3. **Zero Automated Python Tests in CI:** The original `.github/workflows/ci.yml` ran Java Maven tests for `sleep-backend` but printed `"No pytest tests found — skipping."` for `sleep-ai` (`0.00%` coverage).
4. **Lint & Security Hygiene Gaps:** **35 Flake8 violations**, **3 Bandit B311 (`CWE-330`)** findings, non-constant-time `X-Internal-Token` comparison (`!=`), and a `Dockerfile` without a `HEALTHCHECK`.

---

## 2. Before vs. After Empirical Results

| Quality Metric | Baseline (`v1.0.0-baseline`) | Reengineered (`v2.0.0`) | Improvement |
| :--- | :---: | :---: | :---: |
| **Peak Cyclomatic Complexity (`radon cc`)** | **14 (Rank C — 4 hotspots)** | **7 (Rank B — 0 Rank C+)** | **-50.0% peak CC** |
| **Average Cyclomatic Complexity** | **4.69** (16 blocks) | **2.83 (Rank A)** (42 blocks) | **-39.7% avg CC** |
| **Maintainability Index (`radon mi`)** | **34.83** (single file) | **65.95 avg** (31.0 – 100.0) | **+89.3% avg MI** |
| **Flake8 Style & Defect Violations** | **35 violations** | **0 violations** | **-100%** |
| **Bandit SAST Findings** | **3 Low (`B311` CWE-330)** | **0 findings** | **-100%** |
| **Automated Pytest Coverage (`sleep-ai`)** | **0 tests (`0.00%`, skipped)** | **10 tests (`93%` coverage)** | **+93% coverage** |
| **Real Functional Defect Remediated** | `exerciseFrequency==0` skipped | Verified via unit regression test | **Bug eliminated** |
| **Release Artifact Rollback Drill** | Manual redeploy | **80.66 ms** restore (`15/15` topics, `RPO=0`) | **Automated rollback** |

---

## 3. Reproducible Commands

```powershell
# 1. Inspect traceable Git reengineering history
git log --oneline --decorate

# 2. Run all automated CI/CD quality, complexity, SAST, pytest (93% cov) & live smoke gates
py scripts/run_ci_pipeline.py

# 3. Run simulated corrupted knowledge_base.json canary failure & automated rollback drill
py scripts/rollback_drill.py --simulate-drill
```
