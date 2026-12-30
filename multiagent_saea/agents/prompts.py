"""主-从多智能体系统的紧凑结构化 Prompt 模板（P3 Token 优化版）。

相比 v45 节省 ~50%+ Prompt/Completion Tokens：
1. 将三合一技能库拆分为轨道专属极简技能卡，每个专职子 Agent 仅接收本轨道字段与约束；
2. 浮点数统一保留 3 位小数，历史记忆仅传 Top-2 精简字段并剔除空值/冗余说明；
3. 要求模型输出紧凑单行 JSON、短文本说明（<= 12 字）。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


DEFAULT_SKILL_PATH = Path(__file__).with_name("skill.md")

COORDINATOR_SYSTEM_PROMPT = """你是昂贵多目标进化优化【主Agent】。统领 evolution/population/surrogate 三子Agent。
结合诊断快照、landscape_fingerprint 与记忆，只输出紧凑合法 JSON（无Markdown，文字<=12字）：
{"track":"evolution","skill_id":"CoordinateSubAgents","innovation_type":"coordination_plan","expected_effect":"简述","validation_plan":{"coupling_mode":"surrogate_first|manifold_expansion|convergence_escape|balanced_synergy","priority_tracks":["surrogate","population","evolution"],"track_weights":{"evolution":0.5,"population":0.5,"surrogate":0.5},"portfolio_quotas":[0.60,0.25,0.15],"directives":{"evolution":"指令","population":"指令","surrogate":"指令"}}}
说明：portfolio_quotas=[exploit,manifold,escape] 合计1；discontinuity高或coverage_deficit高时提高manifold。"""

TRACK_COMPACT_SKILLS: dict[str, str] = {
    "evolution": (
        "轨道=evolution。dual_synthesis模式可合成 operator_expression 并调 SBX/PM 参数；"
        "reference_population/parameter_tuning模式 expression 留空。"
        "变量: parent,pbest,pbest_diff,rand_diff,scale,stagnation,randn,cauchy,levy,lb,ub。"
        "函数: abs,tanh,clip。优先沿 pbest_diff/rand_diff 切向演化。"
        "参数: mutation_scale,mutation_probability,crossover_probability,exploration_weight,formula_mix_weight。"
    ),
    "population": (
        "轨道=population。重构参考方向流形与生态位，两个 expression 留空。"
        "参数: selection_strategy(active_manifold|pbi_niching|asf_nsga3),"
        "reference_bias(0-1,不连续/退化前沿调0.45-0.80),"
        "niche_penalty(0.5-10),offspring_multiplier(1-8),elite_fraction(0.05-0.6)。"
    ),
    "surrogate": (
        "轨道=surrogate。动态合成或切换代理架构与采集策略。"
        "surrogate_family: hybrid_gp_trend|local_partition_gp|matern52_gp|rbf_trend|ard_local_kernel|local_nw"
        "（不连续/多区域优先 local_partition_gp；光滑漏斗优先 hybrid_gp_trend）。"
        "参数: gp_weight,trend_weight,local_weight,ard_strength(0-1),ridge_noise(1e-5..0.2),"
        "length_scale(0.05-2),uncertainty_weight,novelty_weight,"
        "acquisition_mode(pbi_lcb|ehvi_niche|balanced|lcb|novelty|exploit)。"
    ),
}

COMPACT_SKILL_TEXT = "\n".join(TRACK_COMPACT_SKILLS.values())


def load_skill_text(
    path: str | Path | None = None,
    skill_ids: tuple[str, ...] | list[str] | None = None,
) -> str:
    """读取全部 Skill，或只读取主 Agent 指定的技能段落。"""

    skill_path = Path(path) if path is not None else DEFAULT_SKILL_PATH
    if not skill_path.exists():
        return ""
    text = skill_path.read_text(encoding="utf-8")
    if skill_ids is None:
        return text
    requested = {str(item).strip() for item in skill_ids if str(item).strip()}
    if not requested:
        return ""

    lines = text.splitlines()
    prefix: list[str] = []
    selected: list[str] = []
    current_heading = ""
    current_block: list[str] = []

    def flush() -> None:
        if current_heading in requested:
            selected.extend(current_block)

    for line in lines:
        if line.startswith("### "):
            flush()
            current_heading = line[4:].strip()
            current_block = [line]
        elif current_heading:
            current_block.append(line)
        else:
            prefix.append(line)
    flush()
    return "\n".join([*prefix, *selected]).strip()


def build_system_prompt(
    skill_path: str | Path | None = None,
    *,
    skill_ids: tuple[str, ...] | list[str] | None = None,
    include_skill_details: bool = True,
    role: str = "proposal",
    track: str | None = None,
) -> str:
    """按角色与轨道生成极简高密度系统 Prompt（显著降低 Token 成本）。"""

    if role == "coordinator":
        return COORDINATOR_SYSTEM_PROMPT

    if include_skill_details:
        skills = load_skill_text(skill_path, skill_ids=skill_ids) or TRACK_COMPACT_SKILLS.get(str(track or ""), COMPACT_SKILL_TEXT)
    else:
        skills = TRACK_COMPACT_SKILLS.get(str(track or ""), COMPACT_SKILL_TEXT)

    return (
        "你是昂贵多目标SAEA的【专职创新子Agent】。只输出一个紧凑JSON（无Markdown，文字<=12字），字段："
        "track,skill_id,parameters,expected_effect,innovation_id,innovation_type,"
        "operator_expression,acquisition_expression,validation_plan。\n"
        "约束：track与请求一致；skill_id来自available_skills；"
        "避免avoid_quarantined_patterns；不要复制案例innovation_id；"
        "parameter_tuning模式或reference_population下evolution时expression留空。\n"
        f"{skills}"
    )


def _round_compact(value: Any) -> Any:
    if isinstance(value, float):
        return round(value, 3)
    if isinstance(value, dict):
        return {str(k): _round_compact(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_round_compact(v) for v in value]
    return value


def build_user_prompt(request: Any) -> str:
    """把结构化主/子 Agent 请求压缩为极简高信息密度 JSON。"""

    payload = request.as_dict()
    payload["snapshot"] = _round_compact(payload.get("snapshot", {}))
    req_track = str(payload.get("track", ""))

    # 仅保留 Top-2 最相关历史案例与非空核心字段，大幅压缩 Prompt Token
    compact_cases = []
    for case in payload.get("retrieved_cases", [])[:2]:
        if not isinstance(case, dict):
            continue
        action = case.get("action", {}) if isinstance(case.get("action"), dict) else {}
        outcome = case.get("outcome", {}) if isinstance(case.get("outcome"), dict) else {}
        entry: dict[str, Any] = {
            "src": case.get("source", ""),
            "skill": action.get("skill_id", ""),
            "params": _round_compact(action.get("parameters", {})),
            "q": round(float(case.get("retrieval_quality", case.get("score", 0.0))), 3),
        }
        if req_track == "evolution":
            op_expr = str(action.get("operator_expression", "")).strip()
            if op_expr:
                entry["op"] = op_expr[:180]
        if req_track == "surrogate":
            acq_expr = str(action.get("acquisition_expression", "")).strip()
            if acq_expr:
                entry["acq"] = acq_expr[:180]
        out_min = {
            k: round(float(outcome[k]), 3)
            for k in ("hv_gain_per_eval", "hypervolume_gain", "trial_gain", "rank_reliability")
            if k in outcome and isinstance(outcome[k], (int, float))
        }
        if out_min:
            entry["out"] = out_min
        if outcome.get("policy_trial_status"):
            entry["st"] = outcome["policy_trial_status"]
        compact_cases.append(entry)

    compact_payload: dict[str, Any] = {
        "track": req_track,
        "mode": payload.get("innovation_mode", "innovate"),
        "struct": payload.get("structure_mode", "dual_synthesis"),
        "skills": payload.get("available_skills", []),
        "snap": payload["snapshot"],
    }
    if payload.get("focus"):
        compact_payload["focus"] = str(payload["focus"])[:80]
    if compact_cases:
        compact_payload["mem"] = compact_cases
    if payload.get("avoid_quarantined_patterns"):
        compact_payload["avoid"] = list(payload["avoid_quarantined_patterns"])[:3]

    body = json.dumps(compact_payload, ensure_ascii=False, separators=(",", ":"), default=str)
    if getattr(request, "role", "proposal") == "coordinator":
        return f"输出全局协同方案JSON：\n{body}"
    return f"输出本轨道创新动作JSON：\n{body}"
