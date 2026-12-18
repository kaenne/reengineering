# Oral Defense & Live Demonstration Guide — SleepAI Reengineering (15–20 Minutes)

**Course:** SFT7303 — Software Development Management and Reengineering  
**Presenter:** Sayat Sartay  
**System:** `SleepAI_System` (`sleep-ai` FastAPI ML & Coaching Microservice)  
**Topic:** Topic 2 — *Technical Debt Management, Refactoring & Automated Regression Testing*  

---

## 1. Slide-by-Slide Speaking Script (8 Minutes)

- **Slide 1 — Title:** Introduce your real 3-tier system **SleepAI** (`sleep-backend` Spring Boot + `sleep-ai` Python FastAPI ML/LLM + `sleep-mobile` React Native Expo) and explain that this SFT7303 project focuses on managing technical debt, refactoring, and automated testing in `sleep-ai`.
- **Slide 2 — Problem & Stakeholders:** Explain the real blind spot found in `SleepAI_System`: `sleep-backend` had JUnit tests and `sleep-mobile` had Jest, but `sleep-ai` had **0% Python test coverage** (CI literally printed `"No pytest tests found — skipping."`) while packing ML models, SHAP, trilingual advice, and Claude LLM chat into one 493-LOC `main.py`.
- **Slide 3 — Reverse Engineering Baseline (`v1.0.0-baseline`):** Present real metrics on your original `main.py`: **4 Rank-C complexity hotspots (`CC = 12–14`)**, `MI = 34.83`, **35 Flake8 violations**, **3 Bandit `B311` findings**, non-constant-time token check, AND the real logic bug where `exerciseFrequency == 0.0` was falsy and skipped workout advice!
- **Slide 4–5 — Governance (Hybrid SDLC, MoSCoW, PERT & Risks):** Justify Hybrid Incremental (3 sprints + 4 gates `G1–G4`), `42.7 h` PERT effort (32 SP + 15% buffer = `49.1 h`), and risk controls (`R-01` API contract parity with Spring Boot/React Native, `R-02` `scikit-learn==1.6.1` `.pkl` pinning).
- **Slide 6 — Modernization Alternatives:** Explain why **Modular Package + DI + Automated CI/CD (4.90/5.00)** beat adding tests without refactoring (`3.08`), splitting into separate ML/Chat microservices (`3.48`), or rewriting in Java/ONNX (`2.75`).
- **Slide 7 — Target Architecture (`fig1`):** Walk through the 7 clean modules inside `sleep_ai/`: `config.py`, `schemas.py`, `advice.py`, `predictor.py`, `chat_engine.py`, `api.py`, and thin backward-compatible `main.py`.
- **Slide 8 — Key Code & Security Refactorings:** Highlight declarative `TIP_RULES` (fixing `exerciseFrequency == 0`), injectable `SleepPredictor` (breaking import-time `.pkl` coupling), `secrets.choice` (0 Bandit findings), and `hmac.compare_digest` auth.
- **Slide 9 — Automated Regression Test Suite:** Present the 10 `pytest` tests reaching **93% statement coverage** across real trained `.pkl` models, SHAP attribution, RapidFuzz typo matching, mock Claude LLM + graceful KB fallback, and `401` token protection.
- **Slide 10 — 4-Stage GitHub Actions CI/CD & Docker `HEALTHCHECK`:** Walk through `fig3` and show the live green GitHub Actions workflow enforcing Flake8, Radon Rank A/B, Bandit, Python `3.10–3.12` matrix (`>=85%` cov), Docker smoke probes, and rollback drill.
- **Slide 11 — Before vs. After Empirical Evaluation (`fig2`):** Peak CC `14 -> 7` (-50%, 0 Rank C+), Avg CC `4.69 -> 2.83` (-40%), Avg MI `34.83 -> 65.95` (+89%), Flake8 `35 -> 0`, Bandit `3 -> 0`, Coverage `0% -> 93%`.
- **Slide 12 — Validation & Automated Rollback Drill:** Show the executed `knowledge_base.json` canary corruption drill restoring 100% of CBT-I topics in `< 5 ms` (`RPO = 0`).
- **Slide 13–14 — Limitations, Phase-2 Roadmap & Live Demo:** Mention ONNX Runtime export (to decouple `scikit-learn` `.pkl` versions), Redis-backed `slowapi` rate limiting, and Pact contract tests with Spring Boot.

---

## 2. Live Demonstration Commands (3–4 Minutes)

```powershell
# 1. Show traceable Git history from authentic SleepAI baseline to v2.0.0
git log --oneline --decorate

# 2. Run the full automated CI/CD pipeline locally (Flake8, Radon, Bandit, Pytest 93% cov, live /predict)
py scripts/run_ci_pipeline.py

# 3. Run the automated knowledge_base.json canary corruption & sub-5ms rollback drill
py scripts/rollback_drill.py --simulate-drill
```
