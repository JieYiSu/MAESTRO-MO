# Landscape-Gated Surrogate Co-Evolution & MAESTRO-MO

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-brightgreen.svg)](https://www.python.org/)
[![Framework: PyTorch & EvoX](https://img.shields.io/badge/Framework-PyTorch%20%26%20EvoX-orange.svg)](https://github.com/EMI-Group/evox)

Official code and supplementary data release for **"Landscape-gated surrogate co-evolution and an empirical audit of large language model policy orchestration in expensive multi-objective optimization"**, including the fast non-LLM landscape-gated backbone (**`LG-CoEvo`**), the audited hierarchical LLM policy orchestrator (**MAESTRO-MO**), Python/EvoX adaptations of five surrogate-assisted multi-objective evolutionary algorithms (SAEAs), two analytical four-objective autonomous underwater vehicle (AUV) engineering testbeds, WFG cross-benchmark wrappers, zero-LLM control baselines, reproducible experimental scripts, and 35 machine-readable CSV datasets under `supplementary_data/`.

---

## 1. Overview

**MAESTRO-MO** (*multi-agent evolution of strategies through reliability-aware orchestration for multi-objective optimization*) operates on two coupled timescales under a strict function evaluation (FE) budget. Its design comprises three core components:

1. **Hierarchical Multi-Agent Coordination and Arbitration**: A Master Coordinator attributes search bottlenecks across evolution, population management, and surrogate modeling, dispatching three specialized LLM sub-agents in parallel. Proposed modifications undergo leave-one-out (LOO) model screening and archive-based behavioral previews before trust-weighted application.
2. **Landscape-Gated Surrogate–Evolution Co-Evolution (`LG-CoEvo`)**: Initial held-out funnel regression, objective-scale ratios, and evolving minimum-spanning-tree front discontinuity statistics gate the search regime and batch size (`q ∈ {5, 25}`), coupling global/trend general surrogates (`rbf_trend`, `hybrid_gp_trend`, `local_partition_gp`), active-manifold reference relocation (`active_manifold`), Matérn-5/2 Kriging with automatic relevance determination (ARD) selection, and monotone submodular directional expected hypervolume improvement (DirHV-EI) portfolio infill.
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
│   ├── run_p2_local.py                     # Gate traces, RVMM and feasibility tests
│   ├── run_p2_model.py                     # Optional second model benchmark
│   ├── summarize_p2.py                     # Local verification of additional experiments
│   ├── run_p1_followup.py                  # Gate-off and restricted controllers
│   ├── summarize_p1_followup.py            # Gate, controller and WFG comparisons
│   ├── run_backbone_ablation.py            # Paired rule-only mechanism tests
│   ├── run_core_driver_ablation.py         # Single-factor core surrogate/manifold driver ablations (Table S18)
│   ├── summarize_backbone_ablation.py      # Validation and paired statistics
│   ├── run_revision_llm_ablations.py       # Clean isolated LLM ablations (w/o-Rollback, w/o-Coordinator-Clean)
│   ├── build_submission_package.py         # Synchronizes supplementary CSVs and paired_tests.csv
│   └── recompute_revision_audits.py        # Symmetric full-archive, feasibility, effect-size & telemetry audits
├── supplementary_data/             # 35 machine-readable CSV datasets (paired tests, logs, fronts, design_checks)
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
- **Selection.** Main comparisons retain 25 designs from the full 600 evaluations (100 initial and 500 additional). The backbone comparisons use the same archive. The restricted controller experiment, controller component ablations and parameter studies retain 25 designs from the final 50 population members.
- **Controls.** Main LLM comparisons use 12 calls per run. The isolated coordinator ablation uses nine. The rule and random controls share the screening and trial schedule. Only the rule control can propose operator expressions.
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

6. **Rule-only backbone ablations (Tables S10 and S11)**

   ```bash
   python scripts/run_backbone_ablation.py --workers 3 --seeds 10
   python scripts/summarize_backbone_ablation.py --recompute
   ```

   Six variants share the initialization for each of ten seeds on eight four-objective instances. All use 600 function evaluations and zero language model calls. The runner resumes completed jobs from `outputs/backbone_ablation/checkpoint.jsonl`. Use a fresh output directory for a changed protocol. The second command validates the archives, repeats the final selection, recomputes both metrics, and generates the paired comparisons. To reproduce the tests directly from the distributed CSV without rerunning the optimizer, use `python scripts/summarize_backbone_ablation.py --raw supplementary_data/backbone_raw.csv`.

7. **Landscape gating, shared actions and WFG statistics (Tables S6, S12 and S13)**

   Recompute the three sets of paired tests directly from the supplied data, with no language model calls.

   ```bash
   python scripts/summarize_p1_followup.py --released supplementary_data
   ```

   To repeat the 80 gate-off runs and the 1,050 local controller runs, use `python scripts/run_p1_followup.py --workers 3`. It writes new entries to `outputs/p1_followup/checkpoint.jsonl` and resumes after interruptions. Both landscape predicates return false in the experimental subclass. The remaining actions use the original rule controller. Compare against Fixed-25 for a matched batch size and against Rule-Based for the full change.

   The same parameter-only implementation (`w/o-Innovation`) runs with both local backends. The 525 historical language model runs are identified by the source column in `common_action_raw.csv`. They also appear in Table S2. The local backends do not make API requests. The original action proposals need not have identical distributions. In the original workspace, `python scripts/summarize_p1_followup.py` joins the new runs to the original ablation checkpoints and validates them against the backbone archives and the WFG records.

8. **Gate diagnostics, engineering feasibility and model transfer (Tables S14 through S17)**

   ```bash
   python scripts/summarize_p2.py --released supplementary_data
   ```

   This recomputes the paired tests from the distributed tables without querying a service. To reproduce the 220 local runs, use `python scripts/run_p2_local.py --workers 2`. The script saves archives in `outputs/p2_review/archives` and resumes from the local checkpoint. In a workspace containing the original baseline and control records, use `python scripts/summarize_p2.py --only local` to verify the reruns and build the tables. The return-only comparison reuses the 50 standard archives. The search treatment uses cached constraint measurements from the same evaluations. The analytical distance resets are diagnostic only.

   Running `python scripts/run_p2_model.py` is optional and incurs external API costs. It requests a credential without echo, then sends the same benchmark role prompts and diagnostics through the configured OpenAI-compatible chat completions endpoint (`LLM_API_ENDPOINT`) with model ID `glm-5.3-flash`. The design is two tasks, ten seeds, and 12 responses per run. It records request hashes and stores responses locally for interrupted jobs. Only aggregate response metadata and per-run results are distributed. For the recorded study an initial attempt timed out on request eight after seven responses. The subsequent 20 complete runs used 240 responses. The matched `deepseek-flash` and rule records were reused. In a complete workspace, `python scripts/summarize_p2.py --only model` checks the response counts, archive metrics and initial designs. Language model outputs can vary across sessions.

9. **Core non-LLM driver ablations (Table S18)**

   ```bash
   python scripts/run_core_driver_ablation.py --seeds 10 --workers 4 --sync
   ```

   Runs 500 paired zero-API evaluations across 30D DTLZ1–7 and 50D DTLZ2/4/5 (ten seeds, shared 100-LHS initialization, 600 FEs, symmetric full-archive return of 25 solutions) isolating `No-TailCap`, `Local-NW`, `Matern52-GP`, and `Fixed-Ref` relative to `LG-CoEvo`, writing `core_driver_raw.csv` and `core_driver_wilcoxon_holm.csv`.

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
