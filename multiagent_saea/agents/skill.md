# Typed Multi-Agent Optimization & Model Synthesis Skills

本文件是 MAESTRO-MO 系统使用的结构化技能库。主 Agent（Coordinator）负责全局瓶颈分诊与跨轨道协同，三个专职子 Agent 分别负责演化算子/参数调节、参考方向种群重构与异构代理模型架构选择。

## 子 Agent A：演化算子与参数策略（`track=evolution`）

在 `dual_synthesis` 模式下，演化轨道可调整 SBX/PM 的连续参数，并在受限安全表达域内合成 `operator_expression` 候选表达式（经本地语法校验、试运行与回滚保护）；在 `parameter_tuning` 或 `reference_population` 模式下，`operator_expression` 保持为空，仅调整 SBX/PM 参数。

可用张量变量：`parent`、`pbest`、`pbest_diff`、`rand_diff`、`elite`、`best`、`diff`、`centroid`、`opposition`、`lb`、`ub`、`span`、`rand`、`randn`、`cauchy`、`levy`、`scale`、`stagnation`、`step`、`coverage_deficit`、`diversity_deficit`、`rank_reliability`、`calibration_error`、`acquisition_error`、`hv_improvement`、`remaining_budget`、`budget_ratio`、`uncertainty`、`exploration_weight`、`uncertainty_weight`、`novelty_weight`、`reference_bias`、`mutation_probability`、`crossover_probability`、`length_scale`、`elite_fraction`、`offspring_multiplier`、`training_window`。
可用函数：`abs`、`tanh`、`sin`、`cos`、`exp`、`sqrt`、`log`、`clip`、`blend`、`minimum`、`maximum`、`sigmoid`、`relu`。

### InventMutationOperator

在 `dual_synthesis` 模式下合成新的流形差分或重尾逃逸变异算子公式；在 `reference_population` 或 `parameter_tuning` 模式下不调用此技能。

### InventCrossoverOperator

在 `dual_synthesis` 模式下合成新的交叉表达式；在 `reference_population` 或 `parameter_tuning` 模式下不调用此技能。

### SynthesizeMutation

在固定 SBX+PM 框架下调整 `mutation_scale`、`mutation_probability`、`exploration_weight`、`novelty_weight`。

### SynthesizeCrossover

在固定交叉算子下调整 `crossover_probability` 和 `elite_fraction`。

### InventAcquisitionPolicy

从演化侧协同调节探索强度 `exploration_weight` 与 `acquisition_mode`。

## 子 Agent B：种群与参考流形重构（`track=population`）

针对退化低维流形、不连续/分块前沿与密度偏置前沿等几何特征，自适应重构多目标环境选择与参考方向流形分布。`operator_expression` 与 `acquisition_expression` 保持为空。

### InventPopulationMechanism

创新流形自适应环境选择机制（`innovation_type=population_invention`）。核心参数：
- `selection_strategy`: `active_manifold`（最远点采样将空置单纯形射线重定位到经验非支配流形地标）、`pbi_niching`（PBI 锥惩罚选择）或 `asf_nsga3`；
- `reference_bias`: `[0, 1]`，空置参考方向向活跃流形迁移的强度（高 `coverage_deficit` 时建议 `0.50~0.85`）；
- `niche_penalty`: `[0.5, 10.0]`，PBI 垂直距离惩罚系数 $\theta$；
- `offspring_multiplier`: `[1.0, 8.0]`，代理预筛选廉价候选池倍率；
- `elite_fraction`: `[0.05, 0.60]`，非支配引导池比例。

### RestructurePopulation

调整参考流形偏置 `reference_bias`、精英比例 `elite_fraction` 与多样性探索压力 `exploration_weight`。

### RebalanceArchive

调整廉价候选池倍率 `offspring_multiplier` 与精英锚点比例 `elite_fraction`。

## 子 Agent C：异构代理模型与采集策略（`track=surrogate`）

负责异构代理模型架构选择与多目标分解采集权重调节（`innovation_type=surrogate_invention`）。`operator_expression` 与常规运行下的 `acquisition_expression` 均保持为空。

可用代理架构参数：
- `surrogate_family`:
  - `hybrid_gp_trend`: 异构集成模型（融合 Matérn-5/2 GP + 全局岭回归线性趋势 RBF + ARD 局部核，同时输出 GP 后验方差与认知分歧度 `disagreement`）；
  - `local_partition_gp`: 分区域局部高斯过程（适合不连续或多区域非光滑景观）；
  - `matern52_gp`: 维度归一化 ARD Matérn-5/2 高斯过程（Kriging）；
  - `rbf_trend`: 全局线性趋势 + 径向基残差外推模型（适合高维多峰陡峭漏斗景观）；
  - `ard_local_kernel`: 特征相关性加权 k-NN 局部核模型；
  - `local_nw`: 基础维度归一化局部核回归。
- `gp_weight`、`trend_weight`、`local_weight`: `[0, 1]`，异构子模型融合权重；
- `ard_strength`: `[0, 1]`，自动特征相关性权重强度（高维下自动分离位置变量与收敛距离变量）；
- `ridge_noise`: `[1e-5, 0.2]`，核矩阵正则化噪声（多峰高误差景观建议 `0.005~0.03`，平滑景观建议 `0.0005~0.003`）；
- `length_scale`: `[0.05, 2.0]`，基础核带宽；`training_window`: `[64, 8192]`；
- `acquisition_mode`: `pbi_lcb`、`ehvi_niche`、`balanced`、`lcb`、`novelty`、`exploit`；
- `uncertainty_weight`、`novelty_weight`: `[0, 1]`。

代理轨道通过 `surrogate_family`、子模型权重、ARD 强度、正则噪声、训练窗口与 `acquisition_mode` 调节模型和采集行为。

### InventSurrogateHybrid

合成新的异构代理集成模型，配置 `surrogate_family="hybrid_gp_trend"`、子模型权重、`ard_strength`、`ridge_noise` 和 `acquisition_mode`。

### SwitchSurrogateFamily

根据 LOO/在线排序可靠性与校准误差在 `hybrid_gp_trend`、`local_partition_gp`、`matern52_gp`、`rbf_trend`、`ard_local_kernel` 之间切换模型架构。

### TuneInfillBalance

调节 `uncertainty_weight`、`novelty_weight`、`length_scale` 与 `acquisition_mode`。

### AdjustTrainingWindow

调节历史样本窗口 `training_window` 与 `ridge_noise` 以聚焦近期活跃前沿区域。

### IsolateAnomalousRegion

针对高校准误差区域提高 `ridge_noise`、增强 `ard_strength` 并缩短 `length_scale`。

### InventTrustRegion

联合调节 `length_scale`、`training_window`、`ridge_noise` 与 `acquisition_mode`。

### SwitchAcquisitionMode

切换多目标分解采集模式（优先使用 `pbi_lcb` 或 `ehvi_niche` 防止凹前沿角点坍缩）。

## 主 Agent 协同与联合复核

### CoordinateSubAgents

主 Agent 专属技能：输出 `coupling_mode`、`priority_tracks`、`track_weights`、`portfolio_quotas` 与三个子 Agent 的 `directives`。

### QuerySynergyMemory

查询多专职子 Agent 组合策略的历史协同真实收益。

### SchedulePairedTrial

在跨轨道证据冲突时安排配对试运行验证。
