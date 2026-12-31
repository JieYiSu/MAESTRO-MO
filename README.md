# Landscape-Gated Surrogate Co-Evolution & MAESTRO-MO

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-brightgreen.svg)](https://www.python.org/)
[![Framework: PyTorch & EvoX](https://img.shields.io/badge/Framework-PyTorch%20%26%20EvoX-orange.svg)](https://github.com/EMI-Group/evox)

Official code and supplementary data release for **"Landscape-Gated Surrogate Co-Evolution and an Empirical Audit of LLM Policy Orchestration in Expensive Multi-Objective Optimization"**, including the fast non-LLM landscape-gated backbone (**`LG-CoEvo`**), the audited hierarchical LLM policy orchestrator (**MAESTRO-MO**), faithful Python/EvoX reproductions of five recent state-of-the-art (SOTA) surrogate-assisted multi-objective evolutionary algorithms (SAEAs), two analytical four-objective autonomous underwater vehicle (AUV) engineering testbeds, WFG cross-benchmark wrappers, zero-LLM control baselines, reproducible experimental scripts, and all 21 machine-readable CSV datasets under `supplementary_data/`.

---

## 1. Overview

**MAESTRO-MO** (*multi-agent evolution of strategies through reliability-aware orchestration for multi-objective optimization*) operates on two coupled timescales under a strict function evaluation (FE) budget. Its design comprises three core components:

1. **Hierarchical Multi-Agent Coordination and Arbitration**: A Master Coordinator attributes search bottlenecks across evolution, population management, and surrogate modeling, dispatching three specialized LLM sub-agents in parallel. Proposed modifications undergo leave-one-out (LOO) model screening and archive-based behavioral previews before trust-weighted application.
2. **Landscape-Gated Surrogate–Evolution Co-Evolution**: Initial held-out funnel regression, objective-scale ratios, and evolving minimum-spanning-tree front discontinuity statistics gate the search regime and batch size (`q ∈ {5, 25}`), coupling Matérn-5/2 Kriging with automatic relevance determination (ARD) selection and monotone submodular directional expected hypervolume improvement (DirHV-EI) portfolio infill.
3. **Two-Tier Policy Memory and Selective Rollback**: A two-tier retrieval-augmented generation (RAG) store tracks individual actions and coordinated cross-track bundles alongside quarantined failure patterns, while an episodic residual memory discounts optimistic predictions. Each policy update is verified on the next scheduled evaluations, preserving all observations upon rollback.

---

## 2. Repository Structure

```text
MAESTRO-MO/
├── multiagent_saea/
│   ├── agents/                     # Master Coordinator, 3 specialist sub-agents, prompts, skill library, and two-tier RAG memory
│   ├── optimization/               # Landscape profiling, directional Matérn-5/2 Kriging/ARD, DirHV-EI infill, and episodic residual memory
│   ├── runtime/                    # Configuration, typed schemas, and two-timescale EvoX execution workflow
│   ├── baselines/                  # Faithful Python/EvoX implementations of 5 recent SOTA SAEAs
│   │   ├── common.py               # Shared Kriging, RBF, SVR, reference vectors, and EvoX-compatible base interface
│   │   ├── rvmm.py                 # RVMM (Reference vector-assisted adaptive model management)
│   │   ├── dirhv_ego.py            # DirHV-EGO (Directional hypervolume-based efficient global optimization)
│   │   ├── em_saea.py              # EM-SAEA (Ensemble model-based SAEA)
│   │   ├── samoea_tl2m.py          # SAMOEA-TL2M (Two-level model management SAEA)
│   │   └── llm_saea.py             # LLM-SAEA (LLM-driven surrogate-assisted evolutionary algorithm)
│   ├── problems/                   # Four-objective engineering testbeds & WFG wrappers
│   │   ├── auv_path3d.py           # AUV-Path3D: analytical 3D trajectory & velocity planning (D=30, M=4)
│   │   ├── auv_hull_mdo.py         # AUV-HullMDO: analytical Myring hull, propulsion, & shell MDO (D=10, M=4)
│   │   └── wfg_wrapper.py          # EvoX-compatible WFG1/4/6/7/9 wrappers with exact analytical Pareto fronts
│   ├── experiments/                # Shared LHS protocol, HV/IGD+ metrics, Wilcoxon/Holm testing, reporting, and plotting
│   ├── examples/                   # Minimal usage example on DTLZ2
│   └── tests/                      # Unit test suite
├── scripts/
│   ├── run_hyperparameter_sensitivity.py   # LLM call budget (K_LLM) and update rate (eta) sensitivity study
│   ├── run_threshold_sensitivity.py        # Zero-API diagnostic (tau) and trial (G_min) threshold sweep
│   ├── run_wfg_generalization.py           # Cross-benchmark WFG1/4/6/7/9 generalization suite
│   ├── run_revision_controls.py            # Zero-LLM controls (Rule-Based & Random-Policy) on DTLZ/AUV
│   ├── run_revision_llm_ablations.py       # Clean isolated LLM ablations (w/o-Rollback, w/o-Coordinator-Clean)
│   ├── run_prompt_decontamination_check.py # DTLZ4–7 prompt-decontamination check with benchmark-agnostic skill library
│   ├── build_submission_package.py         # Synchronizes all supplementary CSVs and paired_tests.csv (842 rows)
│   └── recompute_revision_audits.py        # Symmetric full-archive, feasibility, effect-size & telemetry audits
├── supplementary_data/             # All 21 machine-readable CSV datasets (paired tests, logs, fronts, design_checks)
├── run_sota_comparison.py          # Main entry point: MAESTRO-MO vs. 5 SOTA baselines on DTLZ1–DTLZ7
├── run_ablation.py                 # Main entry point: Component ablation suite (w/o-Coordinator, w/o-Innovation, w/o-Memory)
├── run_auv_engineering.py          # Main entry point: AUV-Path3D and AUV-HullMDO benchmark suite & visualization
├── .env.example                    # Template for OpenAI-compatible LLM API credentials (key left blank)
├── requirements.txt                # Python dependencies
├── LICENSE                         # MIT License
└── README.md
```

---

## 3. Baselines and Benchmark Protocols

### Implemented SOTA Competitors

| Algorithm | Implementation | Key Mechanism |
| :--- | :--- | :--- |
| **RVMM** | `multiagent_saea/baselines/rvmm.py` | Gaussian Kriging with complementary adaptive and fixed reference vector sets |
| **DirHV-EGO** | `multiagent_saea/baselines/dirhv_ego.py` | Directional expected hypervolume improvement with Matérn-5/2 Kriging and neighborhood exchange |
| **EM-SAEA** | `multiagent_saea/baselines/em_saea.py` | Inverse-MSE weighted ensemble (Gaussian/Matérn Kriging, cubic RBF, SVR) |
| **SAMOEA-TL2M** | `multiagent_saea/baselines/samoea_tl2m.py` | Two-level model management with cubic RBF, shifted density, and uncertainty infill |
| **LLM-SAEA** | `multiagent_saea/baselines/llm_saea.py` | Paired LLM scoring and selection over surrogate families and infill criteria |

### Evaluation Protocol

- **Synthetic Benchmarks**: `DTLZ1`–`DTLZ7` (`M = 4`, `D ∈ {10, 30, 50}`, `25` paired seeds) and out-of-family `WFG1, WFG4, WFG6, WFG7, WFG9` (`M = 4`, `D = 30`, `10` paired seeds, exact analytical fronts).
- **Analytical Engineering Testbeds**: `AUV-Path3D` (`D = 30, M = 4`) and `AUV-HullMDO` (`D = 10, M = 4`), `25` paired random seeds, with feasibility screening and feasible-only HV/IGD⁺ reporting.
- **Budget & Symmetric Selection**: `100` shared Latin hypercube sampling (LHS) initial evaluations + `500` adaptive evaluations = **`600` FEs** per run; all methods return `25` solutions selected from their full `600`-FE archive via nondominated rank and farthest-point spacing.
- **Controls & Equal Call Budget**: Both `MAESTRO-MO` and `LLM-SAEA` perform `12` LLM API calls per run under benchmark-agnostic prompts (`skill.md`); zero-LLM controls (`Rule-Based` and `Random-Policy`) share the exact same action space, diagnostics, previews, and rollback rules.
- **Statistical Testing**: Two-sided paired Wilcoxon signed-rank tests (`α = 0.05`) with Holm–Bonferroni correction; metrics are IGD⁺ (↓, primary) and normalized HV (↑, secondary).

---

## 4. Installation and Configuration

### Requirements

Python 3.10+ with PyTorch, SciPy, NumPy, and EvoX is recommended.

```bash
git clone <repository-url>
cd MAESTRO-MO
pip install -r requirements.txt
```

### LLM API Configuration

Experiments involving `MAESTRO-MO` and `LLM-SAEA` require an OpenAI-compatible LLM endpoint. Copy `.env.example` to `.env` and fill in your credentials locally:

```bash
cp .env.example .env
```

On Windows PowerShell:

```powershell
Copy-Item .env.example .env
```

> **Security Note**: Never commit `.env` or hardcode API keys in source files.

---

## 5. Reproducing Experiments

### Unit Tests

```bash
python -m unittest discover -s multiagent_saea/tests -v
```

### Quick Smoke Test (Zero API Cost, Rule Mode)

```bash
python run_sota_comparison.py --dimensions 10 --problems DTLZ2 --runs 1 --llm-mode rule --output-dir outputs/smoke_check
```

### Full Experimental Suites

1. **DTLZ1–DTLZ7 Comparison (MAESTRO-MO vs. 5 SOTA Baselines)**
   ```bash
   python run_sota_comparison.py
   ```
2. **Component Ablation Study**
   ```bash
   python run_ablation.py
   ```
3. **Hyperparameter and Token-Budget Sensitivity (`K_LLM` and `eta`)**
   ```bash
   python scripts/run_hyperparameter_sensitivity.py
   ```
4. **AUV Engineering Benchmarks (`AUV-Path3D` & `AUV-HullMDO`) and Figures**
   ```bash
   python run_auv_engineering.py
   ```

5. **Zero-LLM Controls, Clean Ablations, WFG Generalization, and Audits**
   ```bash
   python scripts/run_revision_controls.py --workers 2 --runs 25
   python scripts/run_wfg_generalization.py --problems WFG1,WFG4,WFG6,WFG7,WFG9 --n-var 30 --n-objs 4 --runs 10 --workers 2 --llm-mode llm
   python scripts/run_revision_llm_ablations.py --variants w/o-Rollback,w/o-Coordinator-Clean --dimensions 30,50 --problems DTLZ1,DTLZ4,DTLZ7 --runs 10 --workers 2 --backend-mode llm
   python scripts/run_threshold_sensitivity.py --mode rule --runs 10 --workers 2
   python scripts/recompute_revision_audits.py
   ```

---

## 6. Citation

```bibtex
@article{maestro_mo_2026,
  title   = {LLM-Guided Hierarchical Policy Orchestration for Expensive Multi-Objective Optimization},
  author  = {Anonymous Authors},
  journal = {IEEE Transactions on Emerging Topics in Computational Intelligence},
  year    = {2026},
  note    = {Under review}
}
```

---

## 7. License

This project is released under the [MIT License](LICENSE). Third-party dependencies (such as EvoX, PyTorch, NumPy, and SciPy) remain subject to their respective licenses and are installed via `requirements.txt`.
