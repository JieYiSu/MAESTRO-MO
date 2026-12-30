from __future__ import annotations

import unittest
from unittest.mock import patch
import json
import pickle
from http.client import RemoteDisconnected
from urllib.error import HTTPError, URLError
from pathlib import Path

from multiagent_saea.agents.backend import (
    AgentRequest,
    LLMRequestError,
    OpenAICompatibleBackend,
    normalize_chat_endpoint,
)
from multiagent_saea.runtime.config import load_env_file, load_project_env
from multiagent_saea.agents.prompts import build_system_prompt, build_user_prompt, load_skill_text
from multiagent_saea.runtime.types import ReliabilitySnapshot


class PromptConfigTests(unittest.TestCase):
    def test_project_env_is_found_after_runtime_package_move(self) -> None:
        values = load_project_env()

        self.assertTrue(values.get("LLM_ENDPOINT"))
        self.assertTrue(values.get("LLM_MODEL"))

    def test_base_url_is_normalized_to_chat_completions(self) -> None:
        self.assertEqual(
            normalize_chat_endpoint("https://api.deepseek.com"),
            "https://api.deepseek.com/chat/completions",
        )
        self.assertEqual(
            normalize_chat_endpoint("https://provider.example/v1"),
            "https://provider.example/v1/chat/completions",
        )
        self.assertEqual(
            normalize_chat_endpoint("https://provider.example/v1/chat/completions"),
            "https://provider.example/v1/chat/completions",
        )

    def test_load_env_file_parses_comments_quotes_and_values(self) -> None:
        path = Path(__file__).with_name(".tmp_env_test")
        try:
            path.write_text(
                "# comment\nLLM_ENDPOINT=\"http://localhost:8000/v1/chat/completions\"\n"
                "LLM_MODEL=qwen # previous model\nLLM_API_KEY='secret' # old key\n"
                "QUOTED='a # b' # note\nLITERAL=a#b\n",
                encoding="utf-8",
            )
            values = load_env_file(path)
        finally:
            path.unlink(missing_ok=True)

        self.assertEqual(values["LLM_ENDPOINT"], "http://localhost:8000/v1/chat/completions")
        self.assertEqual(values["LLM_MODEL"], "qwen")
        self.assertEqual(values["LLM_API_KEY"], "secret")
        self.assertEqual(values["QUOTED"], "a # b")
        self.assertEqual(values["LITERAL"], "a#b")

    def test_prompt_contains_role_state_and_skill_contract(self) -> None:
        snapshot = ReliabilitySnapshot(0.8, 0.1, 0.1, 0.7, 0.5, 0.4, 0.0, 20)
        request = AgentRequest(
            track="evolution",
            snapshot=snapshot,
            retrieved_cases=(),
            available_skills=("SynthesizeMutation",),
            focus="exploration",
        )

        system_prompt = build_system_prompt()
        user_prompt = build_user_prompt(request)

        self.assertIn("JSON", system_prompt)
        self.assertIn("SynthesizeMutation", user_prompt)
        self.assertIn("exploration", user_prompt)
        self.assertIn("rank_reliability", user_prompt)
        self.assertIn("innovation_type", system_prompt)
        self.assertIn("operator_expression", system_prompt)

    def test_skill_loader_can_select_only_the_requested_skill_sections(self) -> None:
        full = load_skill_text()
        selected = load_skill_text(skill_ids=("InventMutationOperator",))

        self.assertLess(len(selected), len(full))
        self.assertIn("### InventMutationOperator", selected)
        self.assertNotIn("### SwitchSurrogateFamily", selected)

    def test_system_prompt_can_omit_detailed_skill_text(self) -> None:
        compact = build_system_prompt(include_skill_details=False)

        self.assertNotIn("### InventMutationOperator", compact)
        self.assertIn("operator_expression", compact)

    def test_user_prompt_uses_compact_json_serialization(self) -> None:
        snapshot = ReliabilitySnapshot(0.8, 0.1, 0.1, 0.7, 0.5, 0.4, 0.0, 20)
        request = AgentRequest(
            track="evolution",
            snapshot=snapshot,
            retrieved_cases=({"action": {"skill_id": "InventMutationOperator"}},),
            available_skills=("InventMutationOperator",),
        )

        prompt = build_user_prompt(request)

        self.assertNotIn('\n  "', prompt)

    def test_backend_can_be_created_from_env_mapping(self) -> None:
        backend = OpenAICompatibleBackend.from_env(
            {
                "LLM_ENDPOINT": "http://localhost:8000/v1/chat/completions",
                "LLM_MODEL": "qwen-test",
                "LLM_API_KEY": "test-key",
                "LLM_TIMEOUT": "7",
            }
        )

        self.assertEqual(backend.endpoint, "http://localhost:8000/v1/chat/completions")
        self.assertEqual(backend.model, "qwen-test")
        self.assertEqual(backend.api_key, "test-key")
        self.assertEqual(backend.timeout, 7.0)
        self.assertEqual(
            backend.usage_snapshot(),
            {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "failures": 0},
        )

    def test_backend_records_usage_from_a_structured_response(self) -> None:
        backend = OpenAICompatibleBackend.from_env(
            {
                "LLM_ENDPOINT": "http://localhost:8000/v1/chat/completions",
                "LLM_MODEL": "qwen-test",
                "LLM_API_KEY": "test-key",
            }
        )
        request = AgentRequest(
            track="evolution",
            snapshot=ReliabilitySnapshot(0.8, 0.1, 0.1, 0.2, 0.3, 0.2, 0.0, 10),
            retrieved_cases=(),
            available_skills=("SynthesizeMutation",),
        )

        class FakeResponse:
            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc_value, traceback):
                return False

            @staticmethod
            def read() -> bytes:
                return json.dumps(
                    {
                        "choices": [
                            {
                                "message": {
                                    "content": '{"track":"evolution","skill_id":"SynthesizeMutation","parameters":{"mutation_probability":0.3}}'
                                }
                            }
                        ],
                        "usage": {"prompt_tokens": 12, "completion_tokens": 5},
                    }
                ).encode("utf-8")

        with patch("multiagent_saea.agents.backend.urllib_request.OpenerDirector.open", return_value=FakeResponse()):
            backend.generate(request)

        self.assertEqual(
            backend.usage_snapshot(),
            {"calls": 1, "prompt_tokens": 12, "completion_tokens": 5, "failures": 0},
        )

    def test_backend_uses_a_small_role_aware_completion_budget(self) -> None:
        backend = OpenAICompatibleBackend.from_env(
            {
                "LLM_ENDPOINT": "http://localhost:8000/v1/chat/completions",
                "LLM_MODEL": "qwen-test",
                "LLM_API_KEY": "test-key",
            }
        )
        request = AgentRequest(
            track="evolution",
            snapshot=ReliabilitySnapshot(0.8, 0.1, 0.1, 0.2, 0.3, 0.2, 0.0, 10),
            retrieved_cases=(),
            available_skills=("SynthesizeMutation",),
        )

        class FakeResponse:
            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc_value, traceback):
                return False

            @staticmethod
            def read() -> bytes:
                return json.dumps(
                    {
                        "choices": [
                            {
                                "message": {
                                    "content": '{"track":"evolution","skill_id":"SynthesizeMutation","parameters":{"mutation_probability":0.3}}'
                                }
                            }
                        ]
                    }
                ).encode("utf-8")

        captured: dict[str, object] = {}

        def fake_urlopen(http_request, **_kwargs):
            captured.update(json.loads(http_request.data.decode("utf-8")))
            return FakeResponse()

        with patch("multiagent_saea.agents.backend.urllib_request.OpenerDirector.open", side_effect=fake_urlopen):
            backend.generate(request)

        # P3 Token 优化：innovate 子 Agent completion 预算收紧至 384（较旧版 768 减半）
        self.assertEqual(captured["max_tokens"], 384)

    def test_backend_limits_format_retries_to_two_attempts(self) -> None:
        backend = OpenAICompatibleBackend.from_env(
            {
                "LLM_ENDPOINT": "http://localhost:8000/v1/chat/completions",
                "LLM_MODEL": "qwen-test",
                "LLM_API_KEY": "test-key",
            },
            max_retries=0,
            min_request_interval=0.0,
        )
        request = AgentRequest(
            track="evolution",
            snapshot=ReliabilitySnapshot(0.2, 0.8, 0.8, 0.8, 0.8, 0.8, 0.0, 10),
            retrieved_cases=(),
            available_skills=("InventMutationOperator",),
        )

        class FakeResponse:
            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc_value, traceback):
                return False

            @staticmethod
            def read() -> bytes:
                return json.dumps(
                    {
                        "choices": [
                            {
                                "message": {
                                    "content": '{"track":"evolution","skill_id":"InventMutationOperator","parameters":{},"innovation_id":"invalid","innovation_type":"operator_synthesis","operator_expression":"","novelty_claim":"missing"}'
                                }
                            }
                        ]
                    }
                ).encode("utf-8")

        with patch(
            "multiagent_saea.agents.backend.urllib_request.OpenerDirector.open",
            side_effect=[FakeResponse(), FakeResponse()],
        ) as urlopen:
            action = backend.generate(request)

        self.assertEqual(action.skill_id, "ValidationGate")
        self.assertEqual(urlopen.call_count, 2)

    def test_backend_normalizes_track_skill_and_parameter_aliases(self) -> None:
        backend = OpenAICompatibleBackend.from_env(
            {
                "LLM_ENDPOINT": "http://localhost:8000/v1/chat/completions",
                "LLM_MODEL": "qwen-test",
                "LLM_API_KEY": "test-key",
            },
            max_retries=0,
            min_request_interval=0.0,
        )
        request = AgentRequest(
            track="evolution",
            snapshot=ReliabilitySnapshot(0.2, 0.8, 0.8, 0.8, 0.8, 0.8, 0.0, 10),
            retrieved_cases=(),
            available_skills=("SynthesizeMutation",),
            innovation_mode="parameter_tuning",
        )

        class FakeResponse:
            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc_value, traceback):
                return False

            @staticmethod
            def read() -> bytes:
                return json.dumps(
                    {
                        "choices": [
                            {
                                "message": {
                                    "content": '{"track":"surrogate","skill_id":"UnknownSkill","parameters":{"mutation_rate":0.6}}'
                                }
                            }
                        ]
                    }
                ).encode("utf-8")

        with patch(
            "multiagent_saea.agents.backend.urllib_request.OpenerDirector.open",
            return_value=FakeResponse(),
        ):
            action = backend.generate(request)

        self.assertEqual(action.track, "evolution")
        self.assertEqual(action.skill_id, "SynthesizeMutation")
        self.assertEqual(action.parameters["mutation_probability"], 0.6)

    def test_backend_accepts_string_validation_plan_from_llm(self) -> None:
        backend = OpenAICompatibleBackend.from_env(
            {
                "LLM_ENDPOINT": "http://localhost:8000/v1/chat/completions",
                "LLM_MODEL": "qwen-test",
                "LLM_API_KEY": "test-key",
            },
            max_retries=0,
            min_request_interval=0.0,
        )
        request = AgentRequest(
            track="evolution",
            snapshot=ReliabilitySnapshot(0.2, 0.8, 0.8, 0.8, 0.8, 0.8, 0.0, 10),
            retrieved_cases=(),
            available_skills=("SynthesizeMutation",),
            innovation_mode="parameter_tuning",
        )

        class FakeResponse:
            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc_value, traceback):
                return False

            @staticmethod
            def read() -> bytes:
                return json.dumps(
                    {
                        "choices": [
                            {
                                "message": {
                                    "content": '{"track":"evolution","skill_id":"SynthesizeMutation","parameters":{"mutation_probability":0.4},"validation_plan":"screen on 10 candidates"}'
                                }
                            }
                        ]
                    }
                ).encode("utf-8")

        with patch(
            "multiagent_saea.agents.backend.urllib_request.OpenerDirector.open",
            return_value=FakeResponse(),
        ):
            action = backend.generate(request)

        self.assertEqual(action.skill_id, "SynthesizeMutation")
        self.assertEqual(action.parameters["mutation_probability"], 0.4)
        self.assertEqual(action.validation_plan, {})

    def test_backend_retries_a_transient_network_failure(self) -> None:
        backend = OpenAICompatibleBackend.from_env(
            {
                "LLM_ENDPOINT": "http://localhost:8000/v1/chat/completions",
                "LLM_MODEL": "qwen-test",
                "LLM_API_KEY": "test-key",
            },
            max_retries=2,
            retry_backoff=0.0,
        )
        request = AgentRequest(
            track="evolution",
            snapshot=ReliabilitySnapshot(0.8, 0.1, 0.1, 0.2, 0.3, 0.2, 0.0, 10),
            retrieved_cases=(),
            available_skills=("SynthesizeMutation",),
        )

        class FakeResponse:
            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc_value, traceback):
                return False

            @staticmethod
            def read() -> bytes:
                return json.dumps(
                    {
                        "choices": [
                            {
                                "message": {
                                    "content": '{"track":"evolution","skill_id":"SynthesizeMutation","parameters":{"mutation_probability":0.3}}'
                                }
                            }
                        ],
                        "usage": {"prompt_tokens": 2, "completion_tokens": 1},
                    }
                ).encode("utf-8")

        with patch(
            "multiagent_saea.agents.backend.urllib_request.OpenerDirector.open",
            side_effect=[RemoteDisconnected("remote closed the connection"), FakeResponse()],
        ) as urlopen:
            backend.generate(request)

        self.assertEqual(urlopen.call_count, 2)
        self.assertEqual(backend.usage_snapshot()["calls"], 1)
        self.assertEqual(backend.usage_snapshot()["failures"], 0)

    def test_backend_replays_post_request_after_a_temporary_redirect(self) -> None:
        backend = OpenAICompatibleBackend.from_env(
            {
                "LLM_ENDPOINT": "http://localhost:8000/v1/chat/completions",
                "LLM_MODEL": "qwen-test",
                "LLM_API_KEY": "test-key",
            },
            max_retries=0,
            min_request_interval=0.0,
        )
        request = AgentRequest(
            track="evolution",
            snapshot=ReliabilitySnapshot(0.8, 0.1, 0.1, 0.2, 0.3, 0.2, 0.0, 10),
            retrieved_cases=(),
            available_skills=("SynthesizeMutation",),
        )

        class FakeResponse:
            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc_value, traceback):
                return False

            @staticmethod
            def read() -> bytes:
                return json.dumps(
                    {
                        "choices": [
                            {
                                "message": {
                                    "content": '{"track":"evolution","skill_id":"SynthesizeMutation","parameters":{"mutation_probability":0.3}}'
                                }
                            }
                        ]
                    }
                ).encode("utf-8")

        redirect = HTTPError(
            "http://localhost:8000/v1/chat/completions",
            307,
            "Temporary Redirect",
            {"Location": "http://localhost:8000/v1/chat/completions/"},
            None,
        )
        urls: list[str] = []
        bodies = []

        def fake_urlopen(http_request, **_kwargs):
            urls.append(http_request.full_url)
            self.assertEqual(http_request.get_method(), "POST")
            bodies.append(http_request.data)
            if len(urls) == 1:
                raise redirect
            return FakeResponse()

        with patch("multiagent_saea.agents.backend.urllib_request.OpenerDirector.open", side_effect=fake_urlopen):
            backend.generate(request)

        self.assertEqual(bodies[0], bodies[1])
        self.assertEqual(urls, [
            "http://localhost:8000/v1/chat/completions",
            "http://localhost:8000/v1/chat/completions/",
        ])

    def test_backend_turns_payment_errors_into_picklable_failures(self) -> None:
        backend = OpenAICompatibleBackend.from_env(
            {
                "LLM_ENDPOINT": "http://localhost:8000/v1/chat/completions",
                "LLM_MODEL": "qwen-test",
                "LLM_API_KEY": "test-key",
            },
            max_retries=0,
            min_request_interval=0.0,
        )
        request = AgentRequest(
            track="surrogate",
            snapshot=ReliabilitySnapshot(0.8, 0.1, 0.1, 0.2, 0.3, 0.2, 0.0, 10),
            retrieved_cases=(),
            available_skills=("TuneInfillBalance",),
        )
        payment_error = HTTPError(
            "http://localhost:8000/v1/chat/completions",
            402,
            "Payment Required",
            {},
            None,
        )

        with patch(
            "multiagent_saea.agents.backend.urllib_request.OpenerDirector.open",
            side_effect=payment_error,
        ):
            with self.assertRaises(LLMRequestError) as raised:
                backend.generate(request)

        self.assertEqual(raised.exception.status_code, 402)
        self.assertIn("Payment Required", str(raised.exception))
        restored = pickle.loads(pickle.dumps(raised.exception))
        self.assertEqual(restored.status_code, 402)
        self.assertEqual(restored.retryable, raised.exception.retryable)
        self.assertEqual(str(restored), str(raised.exception))

    def test_backend_retries_when_json_response_is_truncated(self) -> None:
        backend = OpenAICompatibleBackend.from_env(
            {
                "LLM_ENDPOINT": "http://localhost:8000/v1/chat/completions",
                "LLM_MODEL": "qwen-test",
                "LLM_API_KEY": "test-key",
            },
            max_retries=0,
            min_request_interval=0.0,
        )
        request = AgentRequest(
            track="evolution",
            snapshot=ReliabilitySnapshot(0.8, 0.1, 0.1, 0.2, 0.3, 0.2, 0.0, 10),
            retrieved_cases=(),
            available_skills=("SynthesizeMutation",),
        )

        class FakeResponse:
            def __init__(self, content: str, finish_reason: str):
                self.payload = {
                    "choices": [{"message": {"content": content}, "finish_reason": finish_reason}],
                    "usage": {"prompt_tokens": 2, "completion_tokens": 1},
                }

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc_value, traceback):
                return False

            def read(self) -> bytes:
                return json.dumps(self.payload).encode("utf-8")

        valid = '{"track":"evolution","skill_id":"SynthesizeMutation","parameters":{"mutation_probability":0.3}}'
        with patch(
            "multiagent_saea.agents.backend.urllib_request.OpenerDirector.open",
            side_effect=[FakeResponse('{"track":"evolution","skill_id":"SynthesizeMutation","parameters":"', "length"), FakeResponse(valid, "stop")],
        ) as urlopen:
            action = backend.generate(request)

        self.assertEqual(action.skill_id, "SynthesizeMutation")
        self.assertEqual(urlopen.call_count, 2)

    def test_backend_rejects_an_invalid_formula_without_aborting_the_run(self) -> None:
        backend = OpenAICompatibleBackend.from_env(
            {
                "LLM_ENDPOINT": "http://localhost:8000/v1/chat/completions",
                "LLM_MODEL": "qwen-test",
                "LLM_API_KEY": "test-key",
            },
            max_retries=0,
            min_request_interval=0.0,
        )
        request = AgentRequest(
            track="evolution",
            snapshot=ReliabilitySnapshot(0.2, 0.8, 0.8, 0.8, 0.8, 0.8, 0.0, 10),
            retrieved_cases=(),
            available_skills=("InventMutationOperator",),
        )

        class FakeResponse:
            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc_value, traceback):
                return False

            @staticmethod
            def read() -> bytes:
                return json.dumps(
                    {
                        "choices": [
                            {
                                "message": {
                                    "content": json.dumps(
                                        {
                                            "track": "evolution",
                                            "skill_id": "InventMutationOperator",
                                            "parameters": {},
                                            "innovation_id": "incomplete_formula",
                                            "innovation_type": "operator_synthesis",
                                            "operator_expression": "",
                                            "novelty_claim": "missing formula",
                                        }
                                    )
                                }
                            }
                        ],
                        "usage": {"prompt_tokens": 2, "completion_tokens": 1},
                    }
                ).encode("utf-8")

        with patch(
            "multiagent_saea.agents.backend.urllib_request.OpenerDirector.open",
            side_effect=[FakeResponse(), FakeResponse()],
        ) as urlopen:
            action = backend.generate(request)

        self.assertEqual(action.innovation_type, "validation")
        self.assertEqual(action.skill_id, "ValidationGate")
        self.assertEqual(action.operator_expression, "")
        self.assertEqual(urlopen.call_count, 2)


