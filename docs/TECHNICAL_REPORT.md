# Integrated Software Development Management and Reengineering Technical Report

**Project Title:** Technical Debt Management, Modular Refactoring, and Automated Regression Verification for the *SleepAI* ML & Coaching Microservice (`sleep-ai`)  
**Course:** SFT7303 — Software Development Management and Reengineering (Master's Level)  
**Selected Topic:** Topic 2 — *Technical Debt Management and Refactoring* (integrated with Automated Regression Testing & CI/CD Quality Gates)  
**Student Name:** Sayat Sartay  
**Upstream Original System:** https://github.com/kaenne/SleepAI_System  
**Reengineering Repository & Tags:** https://github.com/kaenne/reengineering (`v1.0.0-baseline` $\rightarrow$ `v2.0.0`)  
**Submission Date:** December 2026  

---

## Executive Summary

**SleepAI** (`github.com/kaenne/SleepAI_System`) is a three-tier sleep analytics and AI coaching system integrating a Spring Boot Java 21 backend (`sleep-backend`), a React Native Expo mobile application (`sleep-mobile`), and a Python FastAPI machine-learning and LLM coaching microservice (`sleep-ai`). While the Java backend and mobile client already possessed automated test suites in CI, reverse engineering of the production `sleep-ai` service (`tag: v1.0.0-baseline`) revealed significant accumulated technical debt: a **493-LOC monolithic `main.py`** mixing HTTP routing, import-time `.pkl` ML model loading, SHAP explainability, localized RU/EN/KZ rule advice, RapidFuzz knowledge-base search, and Anthropic Claude LLM orchestration.

Static analysis of `v1.0.0-baseline` identified **4 Rank-C complexity hotspots** (`generate_message` CC=14, `find_matching_topics` CC=14, `predict_sleep_quality` CC=12, `_llm_reply` CC=12), a low Maintainability Index (**34.83**), **35 Flake8 style/quality violations**, **3 Bandit SAST findings (`B311` CWE-330)**, non-constant-time `X-Internal-Token` authentication (`!=`), a real production logic bug (`exerciseFrequency == 0.0` evaluated falsy and silently skipped workout advice), and **0% Python test coverage** (the original `.github/workflows/ci.yml` literally printed `"No pytest tests found — skipping."`).

Executing a **Hybrid Incremental (Scrumban + 4 Verification Stage Gates)** governance plan with Three-Point PERT effort estimation (**42.5 ideal engineering hours**, 32 Story Points), we refactored `sleep-ai/main.py` into a clean, dependency-injected 7-module package (`sleep_ai/`) while preserving 100% REST contract compatibility with `sleep-backend` and `sleep-mobile`. Measured improvements include:

- **Complexity Reduction:** Peak Cyclomatic Complexity dropped by **50.0%** (**14 Rank C $\rightarrow$ 7 Rank B**, with **0 Rank C/D/E/F blocks** across 42 analyzed blocks); average complexity fell by **39.7%** (**4.69 $\rightarrow$ 2.83 Rank A**).
- **Maintainability & Lint Hygiene:** Average Maintainability Index rose by **89.3%** (**34.83 $\rightarrow$ 65.95**, reaching `100.0` in `schemas.py` and `main.py`), and Flake8 violations dropped from **35 to 0**.
- **Security & Correctness:** Bandit SAST issues fell from **3 to 0** (`secrets.choice`), internal authentication was hardened with constant-time `hmac.compare_digest`, and the `exerciseFrequency == 0.0` bug was eliminated and locked down with a unit regression test.
- **Automated Testing & CI/CD Resilience:** Automated `pytest` coverage rose from **0.00% to 92.62%** (10 tests covering real trained `.pkl` models, SHAP, RapidFuzz, LLM fallback, and auth), enforced across Python `3.10 / 3.11 / 3.12` in GitHub Actions alongside a hardened `Dockerfile` (`HEALTHCHECK`) and an **80.66 ms** `knowledge_base.json` automated rollback drill (`15/15` CBT-I topics, `RPO = 0`).

---

## 1. Problem Definition, Stakeholders, Constraints & Objectives

### 1.1 System Context and Business Problem
Within **SleepAI_System**, `sleep-ai` serves as the intelligence engine called by `sleep-backend` (Spring Boot) over `X-Internal-Token`-authenticated HTTP endpoints (`/predict` and `/chat`). It predicts overall sleep quality (`model_quality.pkl`), sleep phase proportions and awakenings (`model_phases.pkl`), computes SHAP top-3 feature attributions (`shap_background.pkl`), generates trilingual advice (`ru`, `en`, `kz`), and provides CBT-I coaching via Anthropic Claude with an offline RapidFuzz `knowledge_base.json` fallback.

In its baseline state (`v1.0.0-baseline`), `sleep-ai` created three concrete engineering risks:
1. **Untested AI Service in Production CI:** While `sleep-backend` ran JUnit (`mvn test`) and `sleep-mobile` ran Jest (`npx jest`), the `sleep-ai` CI job only ran `import main` and printed `"No pytest tests found — skipping."`. Silent regressions—such as the discovered `exerciseFrequency == 0` falsy-zero bug—reached production undetected.
2. **Import-Time Coupling & High Complexity:** Loading 4 `.pkl` files, `shap.TreeExplainer`, `knowledge_base.json`, and the Anthropic client at module import time made unit testing fragile and concentrated 4 Rank-C functions (`CC = 12–14`) inside a single 493-line file.
3. **Weak Release Verification & Rollback:** The `sleep-ai/Dockerfile` lacked a container `HEALTHCHECK`, and updating `knowledge_base.json` or `.pkl` model artifacts had no automated post-deploy invariant verification or rollback guard.

### 1.2 Stakeholder Analysis

| Stakeholder | Primary Concern | Impact of Baseline Debt | Modernization Expectation |
| :--- | :--- | :--- | :--- |
| **SleepAI Mobile End Users** | Accurate sleep scores, trilingual RU/EN/KZ tips, reliable CBT-I chat | Sedentary users (`exerciseFrequency=0`) missed workout advice; untested KB edits risk empty chat replies | Regression-tested trilingual advice & verified KB fallback |
| **Backend Engineer (`sleep-backend`)** | Stable JSON contract (`SleepPredictionOutput`, `ChatResponse`) & token security | Breaking changes in `main.py` only caught manually via Postman | 100% REST contract parity + constant-time `X-Internal-Token` auth |
| **ML / AI Engineer (`sleep-ai`)** | Safe iteration on ML features, SHAP, and LLM prompts | Editing 493-LOC `main.py` risks side effects across unrelated features | Clean modular separation (`predictor.py`, `advice.py`, `chat_engine.py`) |
| **DevOps / Course Examiner** | Reproducible CI/CD quality gates, container health, measurable ROI | CI skipped Python tests; no Radon/Flake8/Bandit enforcement | Automated 4-stage CI/CD, Docker `HEALTHCHECK`, sub-minute rollback |

### 1.3 Constraints and Measurable Objectives
- **Constraint 1 (Zero Breaking API Changes):** Endpoints `/`, `/health`, `/predict`, and `/chat`, plus all Pydantic field names (`predictedQuality`, `remPercentage`, `deepSleepPercentage`, `awakeningsCategory`, `awakeningsLabel`, `topFactors`, `message`, `modelVersion`, `reply`) and `uvicorn main:app` startup must remain 100% backward-compatible.
- **Constraint 2 (Preserve Trained ML Models):** Existing `scikit-learn==1.6.1` `.pkl` artifacts and `knowledge_base.json` must continue functioning identically without retraining.
- **OBJ-1 (Complexity):** Eliminate all Radon Rank C/D/E/F functions (reduce peak CC from 14 to $\le 10$).
- **OBJ-2 (Code Hygiene & Security):** Reduce Flake8 violations from 35 to **0** and Bandit SAST findings from 3 to **0**; upgrade auth to constant-time comparison.
- **OBJ-3 (Automated Testing):** Replace skipped CI tests with automated `pytest` regression suite achieving $\ge 85\%$ statement coverage.
- **OBJ-4 (CI/CD & Rollback):** Enforce 4-stage GitHub Actions quality/security/matrix/Docker-smoke gates and verify artifact rollback with $\text{RTO} < 60\text{ s}$ and $\text{RPO} = 0$.

---

## 2. Current-State Assessment, Reverse Engineering & Technical Debt

### 2.1 Architecture & Code-Smell Findings (`v1.0.0-baseline`)
Reverse engineering of `sleep-ai/main.py` revealed a **Single-File Service Monolith** with five prioritized technical-debt items (ranked by Fowler's risk-impact taxonomy):

![SleepAI Architecture Evolution: Monolithic main.py vs. Modular sleep_ai Package](figures/fig1_architecture_evolution.png)

1. **Divergent Change / God Module (`main.py`, 493 LOC):** Six distinct responsibilities (configuration, Pydantic schemas, localized advice, ML/SHAP inference, KB fuzzy search + Claude LLM client, and FastAPI routes) changed for different reasons inside one file.
2. **Complex Conditional Chains (`generate_message`, CC=14) & Real Functional Defect:** Eight sequential `if/elif` branches hid a classic Python falsy-zero bug on line 370 (`if data.exerciseFrequency and data.exerciseFrequency < 2:`), causing `0.0` weekly workouts to suppress exercise advice.
3. **Deeply Nested Search Loop (`find_matching_topics`, CC=14):** A 3-level nested loop (`topics -> keywords -> words`) with a mutable `topic_hit` flag obscured matching logic.
4. **Import-Time Global State Coupling:** Module-level `joblib.load()`, `shap.TreeExplainer`, and `json.load()` executed immediately on `import main`, preventing isolated unit tests without filesystem side effects.
5. **Security & Style Debt:** Non-constant-time `x_internal_token != INTERNAL_API_TOKEN`, 3 Bandit `B311` (`random.choice`) alerts, and 35 Flake8 violations (`E221`, `E302`, `E305`, `E501`, `W293`).

### 2.2 Baseline Static Analysis & Coverage Metrics (`evidence/baseline/`)

| Tool | Metric | Baseline (`v1.0.0-baseline`) | Technical-Debt Assessment |
| :--- | :--- | :---: | :--- |
| **Radon (`raw`)** | Size (LOC / SLOC / LLOC) | 493 LOC / 382 SLOC / 310 LLOC | 100% concentrated in `sleep-ai/main.py` |
| **Radon (`cc`)** | Peak Function Complexity | **14 — Rank C** (4 functions >= 12) | `generate_message`, `find_matching_topics`, `predict_sleep_quality`, `_llm_reply` |
| **Radon (`cc`)** | Average Complexity | **4.69** (16 blocks; 75% Rank A) | Elevated maintenance friction |
| **Radon (`mi`)** | Maintainability Index | **34.83** | Low modularity for a 500-line AI service |
| **Flake8** | Style & Quality Warnings | **35 violations** | `11x E302`, `10x E501`, `9x E221`, `3x W293`, `2x E305` |
| **Bandit SAST** | Security Findings | **3 Low (`B311` CWE-330)** | Pseudo-random `random.choice` + non-constant-time auth |
| **Pytest / CI** | Automated Test Coverage | **0 tests (`0.00%`)** | CI explicitly skipped Python tests |

---

## 3. Project Governance Plan: SDLC, Backlog, Estimation & Risk

### 3.1 SDLC Methodology Selection
We compared Predictive (Waterfall), Pure Scrum, and **Hybrid Incremental (Scrumban + 4 Verification Gates)**. Because reverse engineering `sleep-ai/main.py` uncovered emergent defects (like the `exerciseFrequency == 0` bug and import-time SHAP coupling) while production API parity with `sleep-backend` and `sleep-mobile` required strict release gates, **Hybrid Incremental** was selected: three 2-week iterations bounded by **G1 (Baseline Audit Freeze)**, **G2 (Modular Parity & Coverage >= 85%)**, **G3 (4-Stage CI/CD & Docker Smoke)**, and **G4 (Rollback Drill & Defense Sign-Off)**.

### 3.2 Prioritized Backlog (MoSCoW) & Three-Point PERT Estimation
Using $E = \frac{O + 4M + P}{6}$ in ideal engineering hours:

| ID | Backlog Item | Priority | SP | $O$ (h) | $M$ (h) | $P$ (h) | PERT $E$ (h) | Gate |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **BL-01** | Baseline reverse engineering & Radon/Flake8/Bandit audit of `sleep-ai` | Must | 3 | 3 | 4 | 6 | **4.2** | G1 |
| **BL-02** | Extract `config.py` (constant-time auth) & `schemas.py` contracts | Must | 3 | 2 | 3 | 5 | **3.2** | G2 |
| **BL-03** | Refactor `advice.py` (declarative rules, fix `exerciseFrequency=0` bug) | Must | 5 | 4 | 5 | 8 | **5.3** | G2 |
| **BL-04** | Extract `predictor.py` (`SleepPredictor` DI, ML + SHAP + fallback) | Must | 5 | 5 | 7 | 11 | **7.3** | G2 |
| **BL-05** | Extract `chat_engine.py` (KB matcher + `secrets.choice` + LLM client) | Must | 5 | 4 | 6 | 9 | **6.2** | G2 |
| **BL-06** | Build automated `pytest` regression suite (>=85% coverage) | Must | 5 | 4 | 6 | 10 | **6.3** | G2 |
| **BL-07** | Upgrade CI/CD (4 stages), add Docker `HEALTHCHECK` & rollback drill | Must | 3 | 3 | 5 | 8 | **5.2** | G3/G4 |
| **BL-08** | Author Technical Report, governance docs, and defense presentation | Must | 3 | 3 | 5 | 7 | **5.0** | G4 |
| **BL-09** | Retrain ML models & migrate `sleep-backend` to async gRPC (*Deferred*) | Won't | 13 | — | — | — | *Out of scope* | — |
| **Total** | **In-Scope Delivery (`BL-01` .. `BL-08`)** | — | **32** | **28** | **41** | **64** | **42.7 h** | — |

With a 15% contingency reserve (`6.4 h`), total planned effort is **49.1 hours** over 6 weeks.

### 3.3 Quantitative Risk Register

| Risk ID | Risk Description | $P \times I$ | Mitigation Strategy |
| :--- | :--- | :---: | :--- |
| **R-01** | Breaking JSON contract expected by Spring Boot `sleep-backend` or React Native `sleep-mobile` | $3 \times 5 = \mathbf{15}$ | Preserved exact Pydantic field names & `uvicorn main:app` entrypoint; verified by `test_api_health_root_auth_predict_and_chat`. |
| **R-02** | `scikit-learn` `.pkl` serialization mismatch across Python versions in CI matrix | $4 \times 4 = \mathbf{16}$ | Pinned `scikit-learn==1.6.1` in `requirements.txt` and verified real `.pkl` inference across Python `3.10 / 3.11 / 3.12` in CI. |
| **R-03** | Corrupted `knowledge_base.json` deployment breaking offline CBT-I chat fallback | $3 \times 4 = \mathbf{12}$ | Graceful fallback to default follow-up + automated pre-release snapshot & rollback drill (`scripts/rollback_drill.py`). |
| **R-04** | Scope creep into modifying Java `sleep-backend` and React Native `sleep-mobile` simultaneously | $4 \times 4 = \mathbf{16}$ | Scoped refactoring strictly to `sleep-ai` (highest debt / 0% test coverage) while keeping `BL-09` out of scope. |

---

## 4. Modernization Strategy Justification & Target Design

### 4.1 Weighted Comparison of Modernization Alternatives

| Criterion (Weight) | Alt A: Add Tests Only (Leave `main.py` Monolithic) | Alt B (Selected): Modular Package + DI + Automated CI/CD | Alt C: Split `sleep-ai` into Separate ML & Chat Microservices | Alt D: Rewrite AI Service in Java/ONNX Inside `sleep-backend` |
| :--- | :---: | :---: | :---: | :---: |
| **Debt & Complexity Reduction (30%)** | 1.5 / 5 (4 Rank-C hotspots remain) | **5 / 5** (0 Rank C+; avg MI +89%) | 4.5 / 5 (Clean split, extra ops) | 4 / 5 (Eliminates Python runtime) |
| **Testability & CI Speed (25%)** | 2 / 5 (Import-time `.pkl` coupling) | **5 / 5** (Injectable predictor/LLM, 93% cov) | 3.5 / 5 (2 CI pipelines + networking) | 3 / 5 (Complex SHAP/ONNX export) |
| **Schedule & Budget Fit (20%)** | **5 / 5** (~10 h) | **4.5 / 5** (42.7 h PERT) | 2.5 / 5 (~90 h; extra Docker/gateway) | 1.5 / 5 (>140 h; high ML parity risk) |
| **API Compatibility & Risk (25%)** | 4.5 / 5 (No structural change) | **5 / 5** (Zero breaking API changes) | 3 / 5 (Requires backend routing changes) | 2 / 5 (Risk of ML prediction drift) |
| **Weighted Score (Max 5.00)** | **3.08 / 5.00** | **4.90 / 5.00 (SELECTED)** | **3.48 / 5.00** | **2.75 / 5.00** |

**Strategic Rationale:** Alternative B achieves the highest score (**4.90/5.00**) by directly eliminating technical debt where it hurts most—inside `sleep-ai/main.py`—via **Dependency Injection (`create_app`)** and **Clean Modular Decomposition** without forcing breaking changes onto `sleep-backend` or `sleep-mobile`.

### 4.2 Target Modular Architecture (`sleep-ai/sleep_ai/` v2.2.0)
- `sleep_ai/config.py`: Frozen `Settings.from_env()` + constant-time `verify_internal_token()` (`hmac.compare_digest`).
- `sleep_ai/schemas.py`: Exact Pydantic v2 request/response contracts (`SleepDataInput`, `SleepPredictionOutput`, `SleepPredictionLegacy`, `ChatRequest`, `ChatResponse`).
- `sleep_ai/advice.py`: Declarative `TIP_RULES` table replacing 8 nested conditionals (CC dropped `14 -> 4`), fixing `exerciseFrequency == 0.0`, and encapsulating RU/EN/KZ localization.
- `sleep_ai/predictor.py`: Injectable `SleepPredictor` class separating feature engineering (`build_quality_frame`, `build_phases_frame`), ML inference, heuristic fallback, and SHAP attribution (`shap_top_factors`).
- `sleep_ai/chat_engine.py`: `KnowledgeBaseMatcher` (two-pass exact + RapidFuzz search using `secrets.choice`), `LLMChatClient` (Anthropic Claude prompt caching + 6-turn history sanitization), and `SleepChatService` fallback orchestrator.
- `sleep_ai/api.py` & `main.py`: FastAPI `create_app()` factory preserving `uvicorn main:app` and `import main` compatibility.

---

## 5. Implementation, Automated Testing & CI/CD Evidence

### 5.1 Traceable Git History
- `v1.0.0-baseline` (`chore(baseline)`): Authentic `SleepAI_System/sleep-ai` baseline (`main.py`, `.pkl` models, `knowledge_base.json`, `Dockerfile`, original `ci.yml`).
- Commit 2 (`docs(audit)`): Baseline Radon, Flake8, and Bandit reports archived in `evidence/baseline/`.
- Commit 3 (`refactor(sleep-ai)`): Modular decomposition into `sleep_ai/` and `exerciseFrequency == 0.0` bug fix.
- Commit 4 (`test(sleep-ai)`): 10 automated `pytest` tests reaching **93% statement coverage**.
- Commit 5 / `v2.0.0` (`ci(devops)`): Upgraded 4-stage `.github/workflows/ci.yml`, `Dockerfile` `HEALTHCHECK`, local CI runner, and rollback drill script.

### 5.2 Multi-Stage CI/CD Pipeline & Automated Regression Suite
![SleepAI 4-Stage Automated CI/CD and Rollback Pipeline](figures/fig3_cicd_pipeline_flow.png)

Replacing the legacy `"No pytest tests found — skipping."` stub, `.github/workflows/ci.yml` enforces four automated gates:
1. **Stage 1 — Lint, Complexity & SAST Gate:** `flake8 --max-line-length=100` (0 issues), `radon cc -nc` (blocks any Rank C+ function), and `bandit -r sleep_ai main.py` (0 findings).
2. **Stage 2 — Pytest Matrix (`3.10 / 3.11 / 3.12`):** Backward-compatible `import main` smoke check + 10 regression tests enforcing `--cov-fail-under=85` (actual: **93%**) with JUnit/coverage XML artifact upload.
3. **Stage 3 — Hardened Container & Live Smoke Test:** Non-root Docker build (`appuser` + native `HEALTHCHECK`) followed by live `curl` verification of `GET /health` and authenticated `POST /predict`.
4. **Stage 4 — Artifact Snapshot & Rollback Guard:** Executes `scripts/rollback_drill.py --simulate-drill` to verify sub-second recovery from a corrupted `knowledge_base.json` release.

---

## 6. Evaluation, Security Verification & Rollback Validation

### 6.1 Before vs. After Quantitative Evaluation
![SleepAI Before vs. After Quantitative Quality, Security, and Coverage Metrics](figures/fig2_before_after_metrics.png)

| Quality Dimension | Metric | Baseline (`v1.0.0-baseline`) | Reengineered (`v2.0.0`) | Delta / Outcome |
| :--- | :--- | :---: | :---: | :--- |
| **Complexity** | Peak Cyclomatic Complexity (`radon cc`) | **14 (Rank C — 4 blocks)** | **7 (Rank B — 0 Rank C+)** | **-50.0% peak CC** |
| **Complexity** | Average Cyclomatic Complexity | **4.69** (16 blocks) | **2.83 (Rank A)** (42 blocks) | **-39.7% avg CC** |
| **Maintainability** | Average Maintainability Index (`radon mi`) | **34.83** | **65.95** (31.0 – 100.0) | **+89.3% avg MI** |
| **Code Hygiene** | Flake8 Lint Violations | **35** | **0** | **-100% violations** |
| **Security** | Bandit SAST Findings & Auth | **3 Low (`B311`) + `!=` auth** | **0 findings + `compare_digest`** | **-100% findings** |
| **Test Assurance** | Automated Pytest Suite & Coverage | **0 tests (`0.00%`, skipped)** | **10 tests (`92.62%` coverage)** | **+92.62% coverage** |
| **Correctness** | Sedentary Advice (`exerciseFrequency=0`) | **Silent bug (skipped)** | **Fixed & regression-tested** | **Verified fixed** |
| **Resilience** | Automated KB Rollback Drill (`RTO / RPO`) | Unverified | **80.66 ms RTO / RPO = 0** | **Deterministic rollback** |

### 6.2 Validation Criteria & Rollback Drill Evidence
Release promotion requires: (1) 0 Flake8 violations, (2) 0 Radon Rank C+ functions, (3) 0 Bandit issues, (4) $\ge 85\%$ pytest coverage across Python `3.10–3.12`, and (5) live Docker `/health` and authenticated `/predict` returning HTTP 200. During the executed rollback drill (`evidence/modernized/rollback_drill_log.txt`), a pre-release snapshot of `knowledge_base.json` (15 CBT-I topics) was captured in **1.66 ms**, a simulated faulty canary wiped all topics (`15 -> 0`), and the automated guard detected the invariant breach and restored 15/15 topics in **80.66 ms** with **RPO = 0**.

---

## 7. Conclusions, Limitations & Future Roadmap

### 7.1 Conclusions
Applying structured **Technical Debt Management & Refactoring** to a real production microservice (`SleepAI_System/sleep-ai`) demonstrated that even a modern-looking FastAPI service can harbor hidden complexity hotspots, untested CI blind spots, and real edge-case bugs (`exerciseFrequency == 0.0`). Decomposing `main.py` into 7 cohesive modules with Dependency Injection halved peak complexity (`14 -> 7`), boosted maintainability by **89.3%**, eliminated all 35 Flake8 and 3 Bandit findings, and raised automated test coverage from **0% to 93%**.

### 7.2 Limitations & Phase-2 Roadmap
1. **Model Binary Coupling:** `scikit-learn==1.6.1` `.pkl` files are version-sensitive; **Phase 2** should export models to **ONNX Runtime** for version-independent, faster inference.
2. **In-Memory Rate Limiting:** `slowapi` uses in-process memory counters; **Phase 2** should connect Redis storage when scaling `sleep-ai` to multiple replicas.
3. **Cross-Service Contract Testing:** **Phase 2** should add Pact consumer-driven contract tests between Spring Boot `sleep-backend` and `sleep-ai`.

---

## 8. Academic Integrity Statement & References

All baseline and modernized static analysis logs, pytest coverage reports, and rollback logs were generated empirically from the real `SleepAI_System/sleep-ai` codebase (`evidence/baseline/` and `evidence/modernized/`). Open-source tools (`FastAPI`, `Pydantic`, `scikit-learn`, `Pytest`, `Radon`, `Flake8`, `Bandit`, `RapidFuzz`) and AI-assisted structuring were used in compliance with course academic integrity guidelines; all code, tests, and decisions were independently verified.

### References
1. M. Fowler, *Refactoring: Improving the Design of Existing Code*, 2nd ed. Addison-Wesley, 2018.
2. M. C. Feathers, *Working Effectively with Legacy Code*. Prentice Hall, 2004.
3. J. Humble and D. Farley, *Continuous Delivery*. Addison-Wesley, 2010.
4. N. Forsgren, J. Humble, and G. Kim, *Accelerate: The Science of Lean Software and DevOps*. IT Revolution, 2018.
5. T. J. McCabe, "A Complexity Measure," *IEEE Trans. Software Engineering*, vol. SE-2, no. 4, pp. 308–320, 1976.
6. ISO/IEC 25010:2023, *Systems and Software Quality Requirements and Evaluation (SQuaRE)*.
7. OWASP Foundation, *OWASP Top 10:2021 & API Security Top 10*.
