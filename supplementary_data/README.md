# Supplementary Data Archives (`supplementary_data/`)

This directory contains 35 machine-readable CSV datasets accompanying the paper **"Landscape-gated surrogate co-evolution and an empirical audit of large language model policy orchestration in expensive multi-objective optimization"** (`LG-CoEvo` / `MAESTRO-MO`).

All paired tests use two-sided Wilcoxon signed-rank tests (`alpha = 0.05`) with Holm–Bonferroni correction. No personal identifiers, local paths, or API credentials are included in these files.

In paired_tests.csv, positive median_advantage means that the comparator improves on the named reference. The columns sign and sign_holm give raw and Holm-adjusted directions. An equals sign records no detected difference. Each family_id identifies a correction set of family_size tests. Table II uses separate 21-instance families for each original ablation and six-instance families for each follow-up. Table S10 compares each intervention against `Rule-Based` over eight instances per metric. Table S11 counts altered evaluation histories, including changes in evaluation order. Table S6 uses 25 WFG baseline tests per reference and metric. Table S12 uses eight tests per reference and metric. Table S13 groups all three controller pairs across the 21 instances into 63 tests per metric. In these three new comparisons positive median advantages and rank-biserial effects favor the named comparator. Undefined effects indicate all ties. Tables S16 and S17 use six and four comparisons per endpoint, respectively. For strict rates only, a zero paired median takes the sign of the nonzero signed-rank sum. For each original vehicle endpoint, the five baselines across two tasks form a family of ten, and the two additional controls across two tasks form a separate family of four. Empty feasible sets contribute zero hypervolume. Feasible distance averages omit runs with no feasible solution.

## 1. Master Statistical Registry & Summary Tables (18 Files)

| File | Rows | Description |
| :--- | ---: | :--- |
| `paired_tests.csv` | 1,230 | Master paired Wilcoxon and Holm–Bonferroni registry across all 17 studies (`main_full_archive`, `rule_vs_sota_full_archive`, `ablation`, `controls_full_archive`, `wfg_equal_budget`, `sensitivity`, `clean_llm_ablations`, `threshold_sensitivity`, `auv`, `auv_feasible`, `backbone_ablation`, `wfg_rule_vs_sota`, `landscape_gate`, `common_action`, `feasibility_first`, `model_transfer`, `core_driver_ablation`). |
| `dtlz_full_archive_summary.csv` | 126 | Symmetric 600-FE full-archive DTLZ1–7 summary (mean/SD IGD⁺ and HV, HV saturation flag, runtime, tokens) over 25 paired seeds. |
| `dtlz_full_archive_wilcoxon_effects.csv` | 210 | MAESTRO-MO (`Full`) vs. 5 SOTA baselines on symmetric 600-FE full archive, including 95% bootstrap CIs and rank-biserial effect sizes. |
| `dtlz_rule_vs_sota_full_archive.csv` | 210 | `LG-CoEvo` (`Rule-Based`) vs. 5 SOTA baselines on symmetric 600-FE full archive with rank-biserial effect sizes and Holm correction. The rule_sign fields favor the rule method when positive. The sign fields use the registry comparator perspective. |
| `dtlz_controls_vs_full_archive.csv` | 84 | Zero-LLM controls (`Rule-Based`, `Random-Policy`) vs. `Full` on symmetric 600-FE full archive. |
| `wfg_wilcoxon_holm.csv` | 60 | Strict 12.00-call WFG1/4/6/7/9 (`D=30, M=4`, 10 seeds) Wilcoxon and Holm tests. |
| `feasibility_first_tests.csv` | 12 | Two strict endpoints and all three policy pairs on both vehicle tasks. |
| `model_transfer_tests.csv` | 8 | Two model-transfer tasks, two references and two endpoints. |
| `wfg_rule_vs_sota.csv` | 50 | WFG baselines versus LG-CoEvo, with ten paired seeds per comparison. |
| `gate_off_wilcoxon_holm.csv` | 32 | Gate-off versus Fixed-25 and Rule-Based using full archives from eight instances. |
| `common_action_wilcoxon_holm.csv` | 126 | All three parameter-only controller pairs on 21 instances, two metrics and 25 paired seeds. |
| `backbone_wilcoxon_holm.csv` | 80 | Five one-at-a-time rule-based changes on eight instances and two metrics. Rank-biserial effects favor the intervention when positive and are undefined if every pair is tied. |
| `clean_llm_ablations_wilcoxon_holm.csv` | 24 | Follow-up LLM ablations (`w/o-Rollback`, `w/o-Coordinator-Clean`) vs. `Full` (10 paired seeds). |
| `sensitivity_holm_verification.csv` | 48 | Holm–Bonferroni verification for LLM call budget (`K_LLM`) and trust scale (`eta`) sensitivity sweeps (24 tests per metric). |
| `full_variance_sota_vs_ablation.csv` | 21 | Run-to-run sampling variance of identical `Full` settings across independent SOTA and ablation DeepSeek sessions. |
| `auv_feasibility_summary.csv` | 12 | AUV-Path3D and AUV-HullMDO feasibility counts, feasible-only HV/IGD⁺, paired Wilcoxon tests, and HV reproducibility checks (`max_diff = 0.0`). |
| `action_activation_and_memory_summary.csv` | 1 | Aggregate action-activation, arbitration, rollback, and memory telemetry (21 columns, including pooled activation rate and the final acquisition expression flag count) across 525 formal `Full` DTLZ runs. |
| `core_driver_wilcoxon_holm.csv` | 80 | Four single-factor core non-LLM driver ablations (`No-TailCap`, `Local-NW`, `Matern52-GP`, `Fixed-Ref`) vs. `LG-CoEvo` across 10 DTLZ instances and 2 metrics (10 paired seeds, Table S18). |

## 2. Per-Seed Raw Logs, Reference Fronts & Design Records (17 Files)

| File | Rows | Description |
| :--- | ---: | :--- |
| `wfg_raw_results.csv` | 350 | Per-seed WFG1/4/6/7/9 records (7 methods × 5 problems × 10 seeds), including wall-clock, API, and local compute times, calls, tokens, and failure counts. |
| `gate_steps.csv` | 1,600 | Three possibly overlapping landscape tests at each of 20 outer steps per seeded reference run. |
| `failure_diagnostics.csv` | 240 | Three budget checkpoints for two methods and four problem settings over ten seeds. Region counts apply only to DTLZ7. |
| `feasibility_first_raw.csv` | 150 | Strict screening outcomes for three return policies on two tasks with 25 paired seeds. Standard and Rerank share the same 600 evaluations. |
| `feasibility_first_designs.csv` | 3,750 | Returned objective vectors, evaluation indices and violation scores for the three policies. |
| `model_transfer_raw.csv` | 60 | Twenty new model runs and two matched historical controls. Blank usage or validation fields were unavailable or inapplicable. |
| `gate_off_raw.csv` | 80 | Gate-off records. The two reference series come from backbone_raw.csv. |
| `common_action_raw.csv` | 1,575 | 525 historical language model runs plus 525 rule and 525 random runs. Each run retains 25 of the final 50 members. |
| `backbone_raw.csv` | 480 | Six variants on eight instances with seeds 0 through 9. Counts cover actual batches. Digests identify the starting designs and the ordered archive of decisions and objectives. |
| `clean_llm_ablations_raw.csv` | 120 | Per-seed records for `w/o-Rollback` and `w/o-Coordinator-Clean` (6 instances × 2 variants × 10 seeds). |
| `threshold_sensitivity_raw.csv` | 150 | Per-seed zero-API `Rule-Based` threshold sweep (`tau_scale`, `G_min`) across 3 instances × 5 configs × 10 seeds. |
| `auv_per_seed_metrics.csv` | 300 | Per-seed AUV-Path3D and AUV-HullMDO metrics for the 6 primary methods (2 tasks × 6 methods × 25 seeds). |
| `auv_controls_raw.csv` | 100 | Per-seed AUV-Path3D and AUV-HullMDO metrics for zero-LLM controls (`Rule-Based`, `Random-Policy`; 2 tasks × 2 controls × 25 seeds). |
| `auv_pf_path3d.csv` | 331 | Pooled nondominated reference front (4 objectives) used for AUV-Path3D IGD⁺ normalization and distance computation. |
| `auv_pf_hullmdo.csv` | 993 | Pooled nondominated reference front (4 objectives) used for AUV-HullMDO IGD⁺ normalization and distance computation. |
| `design_checks.csv` | 7,500 | Individual returned designs (6 methods × 25 seeds × 25 solutions × 2 tasks, 51 columns) with objective values, 30D decision vectors (`x1`–`x30`), physical screening margins, and feasibility flags. |
| `core_driver_raw.csv` | 500 | Five variants (`LG-CoEvo`, `No-TailCap`, `Local-NW`, `Matern52-GP`, `Fixed-Ref`) × 10 DTLZ instances × 10 paired seeds on symmetric 600-FE full archive (Table S18). |
