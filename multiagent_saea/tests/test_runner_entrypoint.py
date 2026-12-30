from __future__ import annotations

import io
import os
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError
from uuid import uuid4

import run_ablation
from multiagent_saea.agents.backend import LLMRequestError, OpenAICompatibleBackend
from multiagent_saea.experiments.protocol import VARIANTS, agent_schedule, calls_per_trial_slot
from multiagent_saea.experiments.runner import run_experiment, run_one, _audit_budget
from multiagent_saea.runtime import config as runtime_config

from run_ablation import DEFAULT_ABLATION_DIMENSIONS, build_ablation_config


class DeepSeekAccessTests(unittest.TestCase):
    def setUp(self):
        directory = Path(__file__).parent / f".auth_test_{uuid4().hex}"
        directory.mkdir()
        self.addCleanup(directory.rmdir)
        self.addCleanup((directory / "checkpoint.jsonl").unlink, missing_ok=True)
        self.env_path = directory / ".env"
        self.addCleanup(self.env_path.unlink, missing_ok=True)
        self.original = (
            b"\xef\xbb\xbf# local settings\r\nLLM_ENDPOINT=https://api.deepseek.com/chat/completions\r\n"
            b"LLM_MODEL=deepseek-flash\r\nLLM_API_KEY=sk-old # local\r\nLLM_TIMEOUT=120\r\n"
        )
        self.env_path.write_bytes(self.original)
        self.config = replace(build_ablation_config(), output_dir=str(directory))
        self.enterContext(patch.dict(os.environ, {}, clear=False))
        for name in ("LLM_ENDPOINT", "LLM_MODEL", "LLM_API_KEY", "LLM_BASE_URL", "OPENAI_BASE_URL"):
            os.environ.pop(name, None)
        self.enterContext(patch.object(runtime_config, "PROJECT_ENV", self.env_path))
        self.send = self.enterContext(patch("urllib.request.OpenerDirector.open"))
        self.prompt = self.enterContext(patch("getpass.getpass", return_value="sk-new"))
        self.enterContext(patch("sys.stdin.isatty", return_value=True))
        self.output = self.enterContext(redirect_stdout(io.StringIO()))

    def test_401_prompts_once_and_only_saves_an_authenticated_key(self):
        url = "https://api.deepseek.com/models"
        self.send.side_effect = [
            HTTPError(url, 401, "Authorization Required", {}, None),
            io.BytesIO(b'{"object":"list","data":[{"id":"deepseek-flash","object":"model","owned_by":"deepseek"}]}'),
        ]
        # 到达第一条待执行任务时停止，避免实际跑基准问题。
        with patch("multiagent_saea.experiments.runner._independent_runs", side_effect=StopIteration):
            with self.assertRaises(StopIteration):
                run_experiment(self.config)
        self.prompt.assert_called_once()
        requests = [call.args[0] for call in self.send.call_args_list]
        self.assertEqual([(req.get_method(), req.full_url) for req in requests], [("GET", url)] * 2)
        self.assertEqual([req.get_header("Authorization") for req in requests], ["Bearer sk-old", "Bearer sk-new"])
        self.assertEqual(self.env_path.read_bytes(), self.original.replace(b"sk-old", b"sk-new"))
        self.assertEqual(OpenAICompatibleBackend.from_env().api_key, "sk-new")
        self.assertNotIn("sk-old", self.output.getvalue())
        self.assertNotIn("sk-new", self.output.getvalue())

    def test_invalid_replacement_does_not_change_dotenv_or_start_a_job(self):
        self.env_path.write_bytes(self.original.replace(b"sk-old", b"wrong-provider"))
        before = self.env_path.read_bytes()
        self.send.side_effect = HTTPError("https://api.deepseek.com/models", 401, "Unauthorized", {}, None)
        with patch("multiagent_saea.experiments.runner._independent_runs", side_effect=AssertionError("started a job")):
            with self.assertRaises(LLMRequestError) as caught:
                run_experiment(self.config)
        self.assertEqual(caught.exception.status_code, 401)
        self.assertFalse(caught.exception.retryable)
        self.assertIn("LLM_API_KEY", str(caught.exception))
        self.assertNotIn("sk-new", str(caught.exception))
        self.assertEqual(self.env_path.read_bytes(), before)
        self.assertEqual(self.send.call_count, 1)
        self.assertEqual(self.send.call_args.args[0].get_header("Authorization"), "Bearer sk-new")

    def test_missing_deepseek_key_never_uses_another_providers_key(self):
        os.environ["OPENAI_API_KEY"] = "sk-different-provider"
        os.environ["LLM_API_KEY"] = ""
        self.assertFalse(OpenAICompatibleBackend.from_env().api_key)
        with patch("sys.stdin.isatty", return_value=False):
            with patch("multiagent_saea.experiments.runner._independent_runs", side_effect=AssertionError("started a job")):
                with self.assertRaisesRegex(LLMRequestError, "LLM_API_KEY"):
                    run_experiment(self.config)
        self.prompt.assert_not_called()
        self.send.assert_not_called()

    def test_malformed_service_response_does_not_prompt_for_a_new_key(self):
        self.send.return_value = io.BytesIO(b'{"error":"service unavailable"}')
        with self.assertRaises(LLMRequestError):
            run_experiment(self.config)
        self.prompt.assert_not_called()
        self.assertEqual(self.env_path.read_bytes(), self.original)

    def test_cancel_stops_direct_entrypoint_without_traceback_or_api_call(self):
        os.environ["LLM_API_KEY"] = ""
        self.prompt.return_value = ""
        root = self.env_path.parent
        self.addCleanup((root / "protocol.json").unlink, missing_ok=True)
        self.addCleanup((root / "nvar_10").rmdir)
        with patch.object(run_ablation, "OUTPUT_DIR", root):
            with self.assertRaisesRegex(SystemExit, "LLM_API_KEY"):
                run_ablation.main()
        self.send.assert_not_called()
        self.assertFalse((root / "nvar_10" / "checkpoint.jsonl").exists())
        self.assertEqual(self.env_path.read_bytes(), self.original)

    def test_environment_override_is_replaced_only_in_the_current_process(self):
        os.environ["LLM_API_KEY"] = ""
        self.send.return_value = io.BytesIO(b'{"object":"list","data":[{"id":"deepseek-flash"}]}')
        with patch("multiagent_saea.experiments.runner._independent_runs", side_effect=StopIteration):
            with self.assertRaises(StopIteration):
                run_experiment(self.config)
        self.assertEqual(OpenAICompatibleBackend.from_env().api_key, "sk-new")
        self.assertEqual(self.env_path.read_bytes(), self.original)

    def test_temporary_windows_file_lock_and_concurrent_edits(self):
        replace_file = Path.replace
        blocked = True

        def replace_after_unlock(source, target):
            nonlocal blocked
            if blocked:
                blocked = False
                raise PermissionError("file in use")
            return replace_file(source, target)

        with patch.object(Path, "replace", replace_after_unlock):
            runtime_config.save_project_api_key("sk-verified", self.original)
        saved = self.env_path.read_bytes()
        self.assertEqual(saved, self.original.replace(b"sk-old", b"sk-verified"))
        with self.assertRaises(OSError):
            runtime_config.save_project_api_key("sk-stale", self.original)
        self.assertEqual(self.env_path.read_bytes(), saved)


class RunnerEntrypointTests(unittest.TestCase):
    def test_equal_budget_with_invalid_responses_and_empty_memory(self):
        config = replace(build_ablation_config(), device="cpu")
        self.assertEqual(agent_schedule(config), (list(range(100, 600, 50)), [100, 300, 500]))
        self.assertEqual(calls_per_trial_slot(config), 4)
        backend = OpenAICompatibleBackend(
            endpoint="https://example.invalid/chat/completions", model="test", api_key="",
            cache_size=0, max_format_attempts=1, min_request_interval=0.0,
        )
        response = {"choices": [{"message": {"content": "{}"}, "finish_reason": "length"}]}
        with patch.object(backend, "_request_payload", return_value=response) as send:
            for name in VARIANTS:
                send.reset_mock()
                row = run_one("DTLZ2", name, 0, config, backend)
                active = name not in {"NSGA-II", "SAEA-Base"}
                self.assertEqual(send.call_count, 12 if active else 0)
                self.assertEqual(row["memory_retrieval_opportunities"], send.call_count)
                self.assertEqual(row["trial_slots"], 3 if active else 0)
                self.assertEqual(row["policy_trials"], 0)
                self.assertEqual(row["true_evaluations"], 600)
                with self.assertRaises(ValueError):
                    _audit_budget(dict(row, llm_calls=99), config)

    def test_budget_does_not_allow_cache_or_format_retries(self):
        for options in (dict(llm_cache_size=1), dict(llm_max_format_attempts=2), dict(llm_failure_mode="fallback")):
            with self.assertRaises(ValueError):
                replace(build_ablation_config(), **options)

    def test_direct_runner_uses_requested_protocol(self) -> None:
        config = build_ablation_config()

        self.assertEqual(DEFAULT_ABLATION_DIMENSIONS, (10, 30, 50))
        self.assertEqual(config.total_evaluations, 600)
        self.assertEqual(config.iterations, 20)
        self.assertEqual(config.population_size, 50)
        self.assertEqual(config.independent_runs, 25)
        self.assertEqual(config.number_of_results, 25)
        self.assertEqual(config.n_objs, 4)
        self.assertEqual(config.backend_mode, "llm")
        self.assertEqual(config.llm_failure_mode, "raise")
        self.assertEqual(config.llm_min_request_interval, 1.0)
        self.assertEqual(config.parallel_workers, 2)
        self.assertEqual(config.llm_refresh_period, 4)
        self.assertTrue(config.use_coordinator_agent)
        self.assertEqual(config.specialist_tracks, ("evolution", "population", "surrogate"))
        self.assertTrue(config.budget_equalization)
        self.assertEqual(config.llm_job_retries, 2)
        self.assertEqual(config.llm_cache_size, 0)
        self.assertEqual(config.llm_max_format_attempts, 1)


