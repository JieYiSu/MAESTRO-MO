# Multi-Agent SAEA-NSGA-III

本目录实现了面向昂贵多目标优化问题的主从多智能体 SAEA-NSGA-III。EvoX 负责 GPU/CPU 张量演化、参考方向环境选择和真实评估预算控制。多智能体层由 1 个主 Agent（Main Coordinator）与 3 个专职子 Agent 组成，结合两级质量感知 RAG 策略记忆动态调节演化参数、参考方向种群重构和异构代理模型。

## 核心三创新点

1. **主从多智能体诊断协同**
   - 主 Agent 根据 LOO 与在线残差诊断搜索停滞、目标流形覆盖缺失和代理排序失真。
   - 主 Agent 输出全局瓶颈归因、子 Agent 专属指令和信任权重，并通过影子策略试运行与局部回滚保护真实评估预算。

2. **参考方向驱动的种群重构与异构代理协同**
   - `evolution` 子 Agent 根据停滞、覆盖缺陷和代理可靠性调节 SBX/PM 连续参数。正式 v41 不生成算子公式。
   - `population` 子 Agent 创新 `reference_bias`、PBI 锥惩罚、候选池倍率和精英比例。每轮后代生成前，算法把当前种群关联到 NSGA-III 参考射线，优先从稀疏生态位重构父代池，再与少量锦标赛父代混合。
   - `surrogate` 子 Agent 调节 Matérn-5/2 GP、趋势 RBF 与 ARD 局部核的异构架构、模型权重和采集模式。参考方向分解采集用于保持多目标覆盖。

3. **两级质量感知与失败隔离策略记忆**
   - 一级记忆按状态原型召回领域先验和经真实 HV 验证的在线策略。
   - 二级记忆检索跨轨联合策略组，负向隔离区记录回滚失败模式，降低重复退化。

## v41 执行路径

`structure_mode=reference_population` 是正式协议。`operator_expression` 和自由形式 `acquisition_expression` 仅保留用于旧断点兼容，不能进入 v41 执行层。结构创新的实际激活由 `population_restructure_attempts`、`population_restructure_effective` 和 `reference_direction_parent_calls` 记录。

## 目录结构

```text
multiagent_saea/
├── agents/                 主/子 Agent 后端、Prompt、两级 RAG 与技能定义
├── optimization/           NSGA-III 参考方向环境选择、参考方向父代重构与异构代理
├── runtime/                配置、结构化类型与主从协同试运行工作流
├── experiments/            等预算消融协议、HV/IGD+ 指标、Wilcoxon 统计和断点运行器
├── examples/               DTLZ 与通用数字孪生示例
└── tests/                  单元测试套件
```

## 运行单元测试

在 `code` 目录执行：

```powershell
python -m unittest discover -s multiagent_saea/tests -v
```

## 运行消融实验

- 困难场景验证（`10D DTLZ5` 与 `50D DTLZ3/DTLZ5/DTLZ6`）：
  ```powershell
  python run_hard_cases.py
  ```
- 全套 `10D / 30D / 50D` 七个 DTLZ 正式等预算消融：
  ```powershell
  python run_ablation.py
  ```
