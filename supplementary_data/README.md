# Supplementary Data Archives (`supplementary_data/`)

This directory contains all 21 machine-readable CSV datasets accompanying the paper **"Landscape-Gated Surrogate Co-Evolution and an Empirical Audit of LLM Policy Orchestration in Expensive Multi-Objective Optimization"** (`LG-CoEvo` / `MAESTRO-MO`).

All paired tests use two-sided Wilcoxon signed-rank tests (`alpha = 0.05`) with Holm–Bonferroni correction. No personal identifiers, local paths, or API credentials are included in these files.

## 1. Master Statistical Registry & Summary Tables (12 Files)

| File | Rows | Description |
| :--- | ---: | :--- |
| `paired_tests.csv` | 842 | Master paired Wilcoxon and Holm–Bonferroni registry across all 11 studies (`main_full_archive`, `rule_vs_sota_full_archive`, `ablation`, `controls_full_archive`, `wfg_equal_budget`, `sensitivity`, `clean_llm_ablations`, `threshold_sensitivity`, `auv`, `auv_feasible`, `prompt_decontamination`). |
| `dtlz_full_archive_summary.csv` | 126 | Symmetric 600-FE full-archive DTLZ1–7 summary (mean/SD IGD⁺ and HV, HV saturation flag, runtime, tokens) over 25 paired seeds. |
| `dtlz_full_archive_wilcoxon_effects.csv` | 210 | MAESTRO-MO (`Full`) vs. 5 SOTA baselines on symmetric 600-FE full archive, including 95% bootstrap CIs and rank-biserial effect sizes. |
| `dtlz_rule_vs_sota_full_archive.csv` | 210 | `LG-CoEvo` (`Rule-Based`) vs. 5 SOTA baselines on symmetric 600-FE full archive with rank-biserial effect sizes and Holm correction. |
| `dtlz_controls_vs_full_archive.csv` | 84 | Zero-LLM controls (`Rule-Based`, `Random-Policy`) vs. `Full` on symmetric 600-FE full archive. |
| `wfg_wilcoxon_holm.csv` | 60 | Strict 12.00-call WFG1/4/6/7/9 (`D=30, M=4`, 10 seeds) Wilcoxon and Holm tests. |
| `clean_llm_ablations_wilcoxon_holm.csv` | 24 | Isolated clean LLM ablations (`w/o-Rollback`, `w/o-Coordinator-Clean`) vs. `Full` (10 paired seeds). |
| `sensitivity_holm_verification.csv` | 48 | Holm–Bonferroni verification for LLM call budget (`K_LLM`) and trust scale (`eta`) sensitivity sweeps (24 tests per metric). |
| `full_variance_sota_vs_ablation.csv` | 21 | Run-to-run sampling variance of identical `Full` settings across independent SOTA and ablation DeepSeek sessions. |
| `prompt_decontamination_wilcoxon_holm.csv` | 16 | Cleaned benchmark-agnostic prompts vs. original `Full` runs on DTLZ4–7 (`D=30/50`, 10 seeds, symmetric full archive). |
| `auv_feasibility_summary.csv` | 12 | AUV-Path3D and AUV-HullMDO feasibility counts, feasible-only HV/IGD⁺, paired Wilcoxon tests, and HV reproducibility checks (`max_diff = 0.0`). |
| `action_activation_and_memory_summary.csv` | 1 | Aggregate action-activation, arbitration, rollback, and memory telemetry counters (19 columns) across 525 formal `Full` DTLZ runs. |

## 2. Per-Seed Raw Logs, Reference Fronts & Design Records (9 Files)

| File | Rows | Description |
| :--- | ---: | :--- |
| `wfg_raw_results.csv` | 350 | Per-seed WFG1/4/6/7/9 records (7 methods × 5 problems × 10 seeds), including wall-clock, API, and local compute times, calls, tokens, and failure counts. |
| `clean_llm_ablations_raw.csv` | 120 | Per-seed records for `w/o-Rollback` and `w/o-Coordinator-Clean` (6 instances × 2 variants × 10 seeds). |
| `prompt_decontamination_raw.csv` | 80 | Per-seed DTLZ prompt-decontamination runs (8 instances × 10 seeds, 12.00 calls/run, 0 failures). |
| `threshold_sensitivity_raw.csv` | 150 | Per-seed zero-API `Rule-Based` threshold sweep (`tau_scale`, `G_min`) across 3 instances × 5 configs × 10 seeds. |
| `auv_per_seed_metrics.csv` | 300 | Per-seed AUV-Path3D and AUV-HullMDO metrics for the 6 primary methods (2 tasks × 6 methods × 25 seeds). |
| `auv_controls_raw.csv` | 100 | Per-seed AUV-Path3D and AUV-HullMDO metrics for zero-LLM controls (`Rule-Based`, `Random-Policy`; 2 tasks × 2 controls × 25 seeds). |
| `auv_pf_path3d.csv` | 331 | Pooled nondominated reference front (4 objectives) used for AUV-Path3D IGD⁺ normalization and distance computation. |
| `auv_pf_hullmdo.csv` | 993 | Pooled nondominated reference front (4 objectives) used for AUV-HullMDO IGD⁺ normalization and distance computation. |
| `design_checks.csv` | 7,500 | Individual returned designs (6 methods × 25 seeds × 25 solutions × 2 tasks, 51 columns) with objective values, 30D decision vectors (`x1`–`x30`), physical screening margins, and feasibility flags. |
