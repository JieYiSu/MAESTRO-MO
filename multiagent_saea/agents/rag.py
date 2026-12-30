"""状态感知的两级质量感知 RAG 策略记忆库（含跨子智能体协同检索与失败隔离警示）。

记忆条目同时保存搜索状态快照、子 Agent 算法/模型创新动作和真实试运行评估收益：
- 一级检索按当前搜索/代理诊断状态与专职轨道精准召回高收益先验与已验证在线策略；
- 二级检索召回多子智能体联合试运行成功的跨轨道协同策略组（Synergy Memory）；
- 负向隔离区（Quarantine）保留回滚失败模式摘要，防止后续轮次重复提出无效结构。
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import time
from typing import Any, Mapping

from ..runtime.types import AgentAction, ReliabilitySnapshot


class StateAwareRAG:
    """轻量级状态感知两级 JSON 记忆库。"""

    ONLINE_MIN_REWARD = 0.003
    ONLINE_MIN_VERIFIED_GAIN = 0.003
    ONLINE_MIN_HYPERVOLUME_GAIN = 0.001
    ONLINE_MIN_TRIAL_GAIN = 0.001
    ONLINE_MIN_RANK_RELIABILITY = 0.20
    ONLINE_MAX_ERROR = 0.95

    NUMERIC_KEYS = (
        "rank_reliability",
        "calibration_error",
        "acquisition_error",
        "stagnation",
        "diversity_deficit",
        "coverage_deficit",
        "hv_improvement",
    )

    FINGERPRINT_KEYS = (
        "funnel_r2",
        "ruggedness",
        "axis_skew",
        "manifold_degeneracy",
        "discontinuity",
    )

    def __init__(
        self,
        max_records: int = 512,
        storage_path: str | Path | None = None,
        include_priors: bool = True,
        enable_online: bool = True,
    ) -> None:
        if max_records < 1:
            raise ValueError("max_records must be positive")
        self.max_records = int(max_records)
        self.storage_path = Path(storage_path) if storage_path is not None else None
        self.include_priors = bool(include_priors)
        self.enable_online = bool(enable_online)
        self.priors = self._build_prior_records() if self.include_priors else []
        self.records: list[dict[str, Any]] = []
        self._load()

    @staticmethod
    def _build_prior_records() -> list[dict[str, Any]]:
        """加载带诊断状态原型的异构代理模型、流形重构和演化算子先验。"""

        knowledge_path = Path(__file__).with_name("prior_knowledge.json")
        try:
            payload = json.loads(knowledge_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            payload = []
        default_state = {
            "rank_reliability": 0.5,
            "calibration_error": 0.5,
            "acquisition_error": 0.5,
            "stagnation": 0.5,
            "diversity_deficit": 0.5,
            "coverage_deficit": 0.5,
            "hv_improvement": 0.0,
            "remaining_budget": 500,
        }
        if isinstance(payload, list) and payload:
            records = []
            for item in payload:
                if not isinstance(item, dict):
                    continue
                action = AgentAction(
                    track=str(item["track"]),
                    skill_id=str(item["skill_id"]),
                    parameters=dict(item.get("parameters", {})),
                    innovation_id=str(item.get("innovation_id", "")),
                    innovation_type=str(item.get("innovation_type", "parameter_tuning")),
                    operator_expression=str(item.get("operator_expression", "")),
                    acquisition_expression=str(item.get("acquisition_expression", "")),
                    novelty_claim=str(item.get("novelty_claim", "")),
                    validation_plan=dict(item.get("validation_plan", {})),
                ).validated()
                raw_state = item.get("state", {})
                merged_state = dict(default_state)
                if isinstance(raw_state, dict):
                    for key, value in raw_state.items():
                        if key in merged_state:
                            merged_state[key] = value
                prior_score = float(item.get("score", 0.20))
                raw_fp = item.get("landscape_fingerprint", {})
                fp = (
                    {str(k): float(v) for k, v in raw_fp.items()}
                    if isinstance(raw_fp, dict)
                    else {}
                )
                if fp:
                    merged_state["landscape_fingerprint"] = fp
                records.append(
                    {
                        "source": "prior",
                        "prior_family": str(item.get("archetype", "landscape_archetype")),
                        "state": merged_state,
                        "action": action.as_dict(),
                        "outcome": {"status": "prior_knowledge", "strategy_reward": prior_score},
                        "score": prior_score,
                        "synergy_key": action.innovation_id,
                    }
                )
            if records:
                return records
        return []

    def _load(self) -> None:
        if self.storage_path is None or not self.storage_path.exists():
            return
        try:
            payload = json.loads(self.storage_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        if isinstance(payload, list):
            self.records = [item for item in payload if isinstance(item, dict)][-self.max_records :]

    def _persist(self) -> None:
        if self.storage_path is None:
            return
        try:
            self.storage_path.parent.mkdir(parents=True, exist_ok=True)
            self.storage_path.write_text(
                json.dumps(self.records, ensure_ascii=False, indent=2, default=str),
                encoding="utf-8",
            )
        except OSError:
            return

    @staticmethod
    def _state_dict(state: ReliabilitySnapshot | Mapping[str, Any]) -> dict[str, Any]:
        if isinstance(state, ReliabilitySnapshot):
            return state.as_dict()
        return dict(state)

    @classmethod
    def _fingerprint_similarity(
        cls,
        current: Mapping[str, Any],
        previous: Mapping[str, Any],
    ) -> float | None:
        cur_fp = current.get("landscape_fingerprint", {})
        prev_fp = previous.get("landscape_fingerprint", {})
        if not isinstance(cur_fp, Mapping) or not isinstance(prev_fp, Mapping):
            return None
        shared = [k for k in cls.FINGERPRINT_KEYS if k in cur_fp and k in prev_fp]
        if len(shared) < 3:
            return None
        dist = sum(abs(float(cur_fp[k]) - float(prev_fp[k])) for k in shared)
        return math.exp(-dist / max(1.0, float(len(shared)) * 0.45))

    @classmethod
    def _state_similarity(
        cls,
        current: Mapping[str, Any],
        previous: Mapping[str, Any],
    ) -> float:
        state_dist = sum(
            abs(float(current.get(key, 0.0)) - float(previous.get(key, 0.0)))
            for key in cls.NUMERIC_KEYS
        )
        state_sim = math.exp(-state_dist / max(1.0, float(len(cls.NUMERIC_KEYS)) * 0.65))
        # 预算阶段相似度：避免后期精细收敛阶段误回放早期高探索阶段的粗糙策略
        cur_rem = float(current.get("remaining_budget", 300.0))
        prev_rem = float(previous.get("remaining_budget", 300.0))
        stage_diff = min(1.0, abs(cur_rem - prev_rem) / 600.0)
        budget_sim = math.exp(-1.6 * stage_diff)

        fp_sim = cls._fingerprint_similarity(current, previous)
        if fp_sim is not None:
            return 0.42 * state_sim + 0.43 * fp_sim + 0.15 * budget_sim
        return 0.85 * state_sim + 0.15 * budget_sim

    @classmethod
    def _replayable(cls, record: Mapping[str, Any]) -> bool:
        if str(record.get("source", "prior")) != "online":
            return True
        outcome = record.get("outcome", {})
        if not isinstance(outcome, Mapping):
            outcome = {}
        if str(outcome.get("memory_status", "")) in {"rejected", "invalid", "rolled_back"}:
            return False
        if str(outcome.get("policy_trial_status", "")) == "rolled_back":
            return False

        reward_value = outcome.get("strategy_reward", record.get("score", 0.0))
        try:
            reward = float(reward_value)
        except (TypeError, ValueError):
            return False
        if not math.isfinite(reward) or reward < cls.ONLINE_MIN_REWARD:
            return False

        if "hypervolume_gain" in outcome or "trial_gain" in outcome:
            try:
                hypervolume_gain = float(outcome.get("hypervolume_gain", -1.0))
                trial_gain = float(outcome.get("trial_gain", -1.0))
            except (TypeError, ValueError):
                return False
            if not math.isfinite(hypervolume_gain) or not math.isfinite(trial_gain):
                return False
            verified_gain = 0.60 * max(0.0, hypervolume_gain) + 0.40 * max(0.0, trial_gain)
            if verified_gain < cls.ONLINE_MIN_VERIFIED_GAIN or (
                hypervolume_gain < 0.0 and trial_gain < 0.0
            ):
                return False
            if max(hypervolume_gain, trial_gain) < min(
                cls.ONLINE_MIN_HYPERVOLUME_GAIN,
                cls.ONLINE_MIN_TRIAL_GAIN,
            ):
                return False

        reliability_keys = {"rank_reliability", "calibration_error", "acquisition_error"}
        if not reliability_keys.intersection(outcome):
            return True
        try:
            rank_reliability = float(outcome.get("rank_reliability", 0.0))
            calibration_error = float(outcome.get("calibration_error", 1.0))
            acquisition_error = float(outcome.get("acquisition_error", 1.0))
        except (TypeError, ValueError):
            return False
        return (
            math.isfinite(rank_reliability)
            and math.isfinite(calibration_error)
            and math.isfinite(acquisition_error)
            and rank_reliability >= cls.ONLINE_MIN_RANK_RELIABILITY
            and calibration_error <= cls.ONLINE_MAX_ERROR
            and acquisition_error <= cls.ONLINE_MAX_ERROR
        )

    @staticmethod
    def _action_similarity(first: Mapping[str, Any], second: Mapping[str, Any]) -> float:
        similarity = 0.0
        if first.get("skill_id") == second.get("skill_id"):
            similarity += 0.45
        if first.get("innovation_type") == second.get("innovation_type"):
            similarity += 0.15
        first_expression = str(first.get("operator_expression", "")).strip()
        second_expression = str(second.get("operator_expression", "")).strip()
        if first_expression and first_expression == second_expression:
            similarity += 0.30
        first_acq = str(first.get("acquisition_expression", "")).strip()
        second_acq = str(second.get("acquisition_expression", "")).strip()
        if first_acq and first_acq == second_acq:
            similarity += 0.25

        first_parameters = first.get("parameters", {})
        second_parameters = second.get("parameters", {})
        if isinstance(first_parameters, dict) and isinstance(second_parameters, dict):
            shared = set(first_parameters).intersection(second_parameters)
            if shared:
                distance = 0.0
                for key in shared:
                    try:
                        distance += min(
                            1.0,
                            abs(float(first_parameters[key]) - float(second_parameters[key])),
                        )
                    except (TypeError, ValueError):
                        distance += 0.0 if first_parameters[key] == second_parameters[key] else 1.0
                similarity += 0.10 * max(0.0, 1.0 - distance / len(shared))
        return min(1.0, similarity)

    @classmethod
    def _quality_score(
        cls,
        record: Mapping[str, Any],
        query: Mapping[str, Any],
        track: str | None,
    ) -> float:
        outcome = record.get("outcome", {})
        if not isinstance(outcome, Mapping):
            outcome = {}
        try:
            raw_reward = float(
                outcome.get(
                    "strategy_reward",
                    record.get("score", outcome.get("hv_gain_per_eval", 0.0)),
                )
            )
        except (TypeError, ValueError):
            raw_reward = -1.0
        reward = 0.5 + 0.5 * max(-1.0, min(1.0, raw_reward))
        try:
            raw_hypervolume_gain = float(outcome.get("hypervolume_gain", 0.0))
        except (TypeError, ValueError):
            raw_hypervolume_gain = 0.0
        hypervolume_return = 0.5 + 0.5 * max(-1.0, min(1.0, raw_hypervolume_gain))
        rank_reliability = float(outcome.get("rank_reliability", 0.5))
        calibration_error = float(outcome.get("calibration_error", 0.5))
        acquisition_error = float(outcome.get("acquisition_error", 0.5))
        reliability = (
            max(0.0, min(1.0, rank_reliability))
            + max(0.0, min(1.0, 1.0 - calibration_error))
            + max(0.0, min(1.0, 1.0 - acquisition_error))
        ) / 3.0
        state_similarity = cls._state_similarity(
            query,
            record.get("state", {}) if isinstance(record.get("state", {}), Mapping) else {},
        )
        # 使用剩余评估预算差代替墙钟时间，确保记忆衰减完全确定且可复现
        cur_rem = float(query.get("remaining_budget", 300.0))
        rec_state = record.get("state", {}) if isinstance(record.get("state", {}), Mapping) else {}
        rec_rem = float(rec_state.get("remaining_budget", cur_rem))
        recency = math.exp(-abs(cur_rem - rec_rem) / 600.0)

        track_bonus = 0.0
        action = record.get("action", {})
        if track is not None and isinstance(action, Mapping):
            track_bonus = 0.14 if action.get("track") == track else -0.25
        source = str(record.get("source", "prior"))
        source_bonus = 0.12 if source == "online" else 0.0
        return (
            0.30 * reward
            + 0.22 * hypervolume_return
            + 0.27 * state_similarity
            + 0.16 * reliability
            + 0.05 * recency
            + track_bonus
            + source_bonus
        )

    @classmethod
    def _select_diverse(
        cls,
        ranked: list[tuple[float, dict[str, Any]]],
        top_k: int,
        source_balance: bool,
    ) -> list[dict[str, Any]]:
        if not ranked or top_k <= 0:
            return []
        remaining = list(ranked)
        selected: list[dict[str, Any]] = []
        while remaining and len(selected) < top_k:
            best_index = 0
            best_value = float("-inf")
            for index, (quality, record) in enumerate(remaining):
                action = record.get("action", {})
                redundancy = 0.0
                if selected and isinstance(action, Mapping):
                    redundancy = max(
                        cls._action_similarity(action, kept.get("action", {}))
                        for kept in selected
                    )
                source_bonus = 0.0
                if source_balance and selected:
                    selected_sources = {item.get("source") for item in selected}
                    if record.get("source") not in selected_sources:
                        source_bonus = 0.08
                value = quality - 0.25 * redundancy + source_bonus
                if value > best_value:
                    best_index = index
                    best_value = value
            quality, chosen = remaining.pop(best_index)
            annotated = dict(chosen)
            annotated["retrieval_quality"] = round(float(quality), 6)
            annotated["replay_eligible"] = cls._replayable(chosen)
            selected.append(annotated)
        return selected

    def add(
        self,
        state: ReliabilitySnapshot | Mapping[str, Any],
        action: AgentAction,
        outcome: Mapping[str, Any] | None = None,
        score: float = 0.0,
        synergy_key: str | None = None,
    ) -> None:
        if not self.enable_online or not action.changes_policy:
            return
        validated = action.validated()
        record = {
            "source": "online",
            "timestamp": time.time(),
            "state": self._state_dict(state),
            "action": validated.as_dict(),
            "outcome": dict(outcome or {}),
            "score": float(score),
            "synergy_key": synergy_key or validated.skill_id,
        }
        record["replay_eligible"] = self._replayable(record)
        record["memory_status"] = "accepted" if record["replay_eligible"] else "quarantined"
        self.records.append(record)
        self.records.sort(key=lambda item: float(item.get("score", 0.0)), reverse=True)
        del self.records[self.max_records :]
        self._persist()

    def retrieve(
        self,
        state: ReliabilitySnapshot | Mapping[str, Any],
        track: str | None = None,
        top_k: int = 4,
    ) -> list[dict[str, Any]]:
        """按状态相似度和专职轨道精确召回高置信策略记忆。"""

        if top_k <= 0:
            return []
        query = self._state_dict(state)
        pool = [*self.priors, *self.records]
        replayable_pool = [record for record in pool if self._replayable(record)]
        if track is not None:
            replayable_pool = [
                record
                for record in replayable_pool
                if isinstance(record.get("action"), Mapping)
                and record["action"].get("track") == track
            ]
            if not replayable_pool:
                return []

        ranked = [
            (self._quality_score(record, query, track), record)
            for record in replayable_pool
        ]
        ranked.sort(key=lambda item: item[0], reverse=True)
        return self._select_diverse(
            ranked,
            top_k,
            source_balance=self.include_priors and self.enable_online and top_k > 1,
        )

    def quarantined_hints(
        self,
        state: ReliabilitySnapshot | Mapping[str, Any],
        track: str | None = None,
        limit: int = 2,
    ) -> list[str]:
        """提取当前轨道在相似状态下已被回滚隔离的失败模式摘要，防止重复踩坑。"""

        if not self.enable_online or limit <= 0:
            return []
        query = self._state_dict(state)
        failed: list[tuple[float, dict[str, Any]]] = []
        for record in self.records:
            if record.get("memory_status") != "quarantined":
                continue
            action = record.get("action", {})
            if not isinstance(action, Mapping):
                continue
            if track is not None and action.get("track") != track:
                continue
            sim = self._state_similarity(
                query,
                record.get("state", {}) if isinstance(record.get("state", {}), Mapping) else {},
            )
            failed.append((sim, record))
        failed.sort(key=lambda item: item[0], reverse=True)
        hints: list[str] = []
        for _, record in failed[:limit]:
            action = record["action"]
            outcome = record.get("outcome", {}) if isinstance(record.get("outcome"), Mapping) else {}
            hv_g = float(outcome.get("hypervolume_gain", 0.0) or 0.0)
            expr = str(action.get("operator_expression") or action.get("acquisition_expression") or "")
            fam = str(action.get("parameters", {}).get("surrogate_family", ""))
            detail = expr[:72] if expr else (fam or str(action.get("skill_id", "")))
            hints.append(f"avoid {action.get('skill_id')}:{detail} (rolled_back, hv_gain={hv_g:.4f})")
        return hints

    @staticmethod
    def _is_joint_evidence_eligible(record: Mapping[str, Any]) -> bool:
        outcome = record.get("outcome", {})
        if not isinstance(outcome, Mapping):
            return False
        if not outcome.get("evidence_trial", False):
            return True
        if str(outcome.get("evidence_scope", "")) != "joint":
            return False
        if str(outcome.get("joint_trial_status", "")) != "accepted":
            return False
        try:
            surplus = float(outcome.get("joint_surplus", -1.0))
        except (TypeError, ValueError):
            return False
        return math.isfinite(surplus) and surplus > 0.0

    @staticmethod
    def _joint_group_key(record: Mapping[str, Any]) -> tuple[str, str, str]:
        outcome = record.get("outcome", {})
        if not isinstance(outcome, Mapping):
            return (str(record.get("synergy_key", "")), "", "")
        if not outcome.get("evidence_trial", False):
            return (str(record.get("synergy_key", "")), "", "")
        return (
            str(record.get("synergy_key", "")),
            str(outcome.get("evidence_trial_id", "")),
            str(outcome.get("coalition_id", "")),
        )

    def retrieve_synergy(
        self,
        state: ReliabilitySnapshot | Mapping[str, Any],
        skill_ids: list[str],
        top_k: int = 4,
    ) -> list[dict[str, Any]]:
        if top_k <= 0:
            return []
        wanted = {str(skill_id) for skill_id in skill_ids if str(skill_id)}
        if len(wanted) < 2:
            return []

        query = self._state_dict(state)
        groups: dict[tuple[str, str, str], list[tuple[float, dict[str, Any]]]] = {}
        for record in self.records:
            if not self._replayable(record) or not self._is_joint_evidence_eligible(record):
                continue
            synergy_key = str(record.get("synergy_key", ""))
            recorded_skills = {item for item in synergy_key.split("+") if item}
            if not wanted.issubset(recorded_skills):
                continue
            gkey = self._joint_group_key(record)
            groups.setdefault(gkey, []).append((self._quality_score(record, query, track=None), record))

        ranked: list[tuple[float, dict[str, Any]]] = []
        for gkey, items in groups.items():
            tracks = {
                str(r.get("action", {}).get("track", ""))
                for _, r in items
                if isinstance(r.get("action"), Mapping)
            }
            if gkey[1] and len(tracks) < 2:
                continue
            ranked.extend(items)
        ranked.sort(key=lambda item: item[0], reverse=True)
        return self._select_diverse(ranked, top_k, source_balance=False)

    def retrieve_coordinated(
        self,
        state: ReliabilitySnapshot | Mapping[str, Any],
        top_k: int = 1,
    ) -> list[dict[str, Any]]:
        """检索经过多专职子 Agent 联合试运行验证的跨轨道协同记忆组。"""

        if top_k <= 0 or not self.enable_online:
            return []
        query = self._state_dict(state)
        groups: dict[tuple[str, str, str], list[tuple[float, dict[str, Any]]]] = {}
        for record in self.records:
            if (
                str(record.get("source", "")) != "online"
                or not self._replayable(record)
                or not self._is_joint_evidence_eligible(record)
            ):
                continue
            synergy_key = str(record.get("synergy_key", ""))
            if len({item for item in synergy_key.split("+") if item}) < 2:
                continue
            gkey = self._joint_group_key(record)
            groups.setdefault(gkey, []).append((self._quality_score(record, query, track=None), record))
        if not groups:
            return []

        complete_groups: list[tuple[float, tuple[str, str, str], list[dict[str, Any]]]] = []
        for gkey, items in groups.items():
            items.sort(key=lambda pair: pair[0], reverse=True)
            tracks: set[str] = set()
            group_selected: list[dict[str, Any]] = []
            expected_members = 2
            for q_score, item in items:
                outcome = item.get("outcome", {})
                if isinstance(outcome, Mapping) and outcome.get("evidence_trial", False):
                    expected_members = max(2, int(outcome.get("joint_member_count", 2) or 2))
                action = item.get("action", {})
                track = str(action.get("track", "")) if isinstance(action, Mapping) else ""
                if track and track not in tracks:
                    annotated = dict(item)
                    annotated["retrieval_scope"] = "joint"
                    annotated["retrieval_quality"] = round(float(q_score), 6)
                    if gkey[1]:
                        annotated["trial_id"] = gkey[1]
                    if gkey[2]:
                        annotated["coalition_id"] = gkey[2]
                    group_selected.append(annotated)
                    tracks.add(track)
                if len(tracks) >= 3:
                    break
            if len(tracks) >= expected_members:
                mean_q = sum(float(pair[0]) for pair in items[: len(group_selected)]) / float(len(group_selected))
                complete_groups.append((mean_q, gkey, group_selected))

        complete_groups.sort(key=lambda entry: entry[0], reverse=True)
        selected: list[dict[str, Any]] = []
        for _, _, group_selected in complete_groups[:top_k]:
            selected.extend(group_selected)
        return selected

    def context(
        self,
        state: ReliabilitySnapshot | Mapping[str, Any],
        track: str | None = None,
        top_k: int = 4,
    ) -> str:
        return json.dumps(self.retrieve(state, track=track, top_k=top_k), ensure_ascii=False, default=str)
