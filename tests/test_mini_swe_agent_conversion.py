from pathlib import Path
from typing import Any, cast

import pytest

from pier.agents.installed.mini_swe_agent import (
    MiniSweAgent,
    convert_mini_swe_agent_to_atif,
)
from pier.environments.base import BaseEnvironment, ExecResult
from pier.models.agent.context import AgentContext


@pytest.fixture(autouse=True)
def clear_openai_base_urls(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)


class FakeEnvironment:
    def __init__(self, *, agent_install_spec: Any = None) -> None:
        self.agent_install_spec = agent_install_spec
        self.exec_calls: list[dict[str, Any]] = []
        self.uploaded: list[tuple[Path | str, str]] = []

    def agent_process_env(self, env: dict[str, str] | None) -> dict[str, str] | None:
        return env

    async def exec(self, **kwargs: Any) -> ExecResult:
        self.exec_calls.append(kwargs)
        return ExecResult(return_code=0, stdout="", stderr="")

    async def upload_file(self, source_path: Path | str, target_path: str) -> None:
        self.uploaded.append((source_path, target_path))


def test_mini_swe_install_refreshes_litellm_cost_map_backup(tmp_path: Path):
    agent = MiniSweAgent(logs_dir=tmp_path, model_name="openai/gpt-5.5")

    spec = agent.install_spec()

    assert spec.version == "2.4.6"
    assert "uv tool install mini-swe-agent==2.4.6" in spec.steps[-1].run
    assert spec.steps[-1].env == {"LITELLM_LOCAL_MODEL_COST_MAP": "true"}
    assert MiniSweAgent._LITELLM_MODEL_COST_MAP_URL in spec.steps[-1].run
    assert "model_prices_and_context_window_backup.json" in spec.steps[-1].run


def test_mini_swe_explicit_version_overrides_default(tmp_path: Path):
    agent = MiniSweAgent(
        logs_dir=tmp_path,
        model_name="openai/gpt-5.5",
        version="2.3.0",
    )

    spec = agent.install_spec()

    assert spec.version == "2.3.0"
    assert "uv tool install mini-swe-agent==2.3.0" in spec.steps[-1].run


@pytest.mark.parametrize("version", [None, "", "1.14.1"])
def test_mini_swe_rejects_incompatible_runtime_version(
    tmp_path: Path, version: str | None
):
    with pytest.raises(ValueError, match="requires a non-empty 2.x version"):
        MiniSweAgent(
            logs_dir=tmp_path,
            model_name="openai/gpt-5.5",
            version=version,
        )


def test_mini_swe_quotes_explicit_version_in_install_command(tmp_path: Path):
    agent = MiniSweAgent(
        logs_dir=tmp_path,
        model_name="openai/gpt-5.5",
        version="2.4.6; echo unsafe",
    )

    install_command = agent.install_spec().steps[-1].run

    assert "uv tool install 'mini-swe-agent==2.4.6; echo unsafe'" in install_command


@pytest.mark.asyncio
async def test_mini_swe_uploads_and_uses_runtime_agent(tmp_path: Path):
    agent = MiniSweAgent(
        logs_dir=tmp_path,
        model_name="openai/gpt-5.5",
        extra_env={"OPENAI_API_KEY": "test-key", "PYTHONPATH": "/task/python"},
    )
    environment = FakeEnvironment(agent_install_spec=agent.install_spec())

    await agent.setup(cast(BaseEnvironment, environment))
    await agent.run("Fix the bug", cast(BaseEnvironment, environment), AgentContext())

    source, target = environment.uploaded[0]
    assert Path(source).name == "mini_swe_agent_runtime.py"
    assert target == "/opt/pier-mini-swe-runtime/pier_minisweagent.py"
    secure_dir_call = environment.exec_calls[1]["command"]
    assert environment.exec_calls[1]["user"] == "root"
    assert "rm -rf -- /opt/pier-mini-swe-runtime" in secure_dir_call
    assert "mkdir -p -- /opt/pier-mini-swe-runtime" in secure_dir_call
    assert "chown root:root -- /opt/pier-mini-swe-runtime" in secure_dir_call
    assert "chmod 0755 -- /opt/pier-mini-swe-runtime" in secure_dir_call
    secure_file_call = environment.exec_calls[2]["command"]
    assert environment.exec_calls[2]["user"] == "root"
    assert (
        "chown root:root -- /opt/pier-mini-swe-runtime/pier_minisweagent.py"
        in secure_file_call
    )
    assert (
        "chmod 0644 -- /opt/pier-mini-swe-runtime/pier_minisweagent.py"
        in secure_file_call
    )
    run_call = environment.exec_calls[-1]
    assert (
        "--agent-class=pier_minisweagent.SubmittedResultInteractiveAgent"
        in run_call["command"]
    )
    assert run_call["command"].startswith(
        'set -o pipefail; export PYTHONPATH="/opt/pier-mini-swe-runtime"; '
        '. "$HOME/.local/bin/env"; '
    )
    assert run_call["env"]["PYTHONPATH"] == "/task/python"


@pytest.mark.parametrize("config_source", ["yaml", "file"])
@pytest.mark.parametrize(
    "agent_class_config",
    ["custom.module.CustomAgent", ""],
    ids=["custom", "null"],
)
@pytest.mark.asyncio
async def test_mini_swe_respects_custom_agent_class(
    tmp_path: Path, config_source: str, agent_class_config: str
):
    config = f"agent:\n  agent_class: {agent_class_config}\n"
    kwargs = {"config_yaml": config}
    if config_source == "file":
        config_path = tmp_path / "mini.yaml"
        config_path.write_text(config)
        kwargs = {"config_file": str(config_path)}
    agent = MiniSweAgent(
        logs_dir=tmp_path,
        model_name="openai/gpt-5.5",
        extra_env={"OPENAI_API_KEY": "test-key", "PYTHONPATH": "/image/python"},
        **kwargs,
    )
    environment = FakeEnvironment()

    await agent.run("Fix the bug", cast(BaseEnvironment, environment), AgentContext())

    run_call = environment.exec_calls[-1]
    assert "--agent-class=" not in run_call["command"]
    assert "export PYTHONPATH=" not in run_call["command"]
    assert run_call["env"]["PYTHONPATH"] == "/image/python"
    assert "-c /tmp/mswea-config/custom.yaml" in run_call["command"]


def test_mini_swe_cost_limit_zero_is_config_override(tmp_path: Path):
    agent = MiniSweAgent(logs_dir=tmp_path, model_name="openai/gpt-5.5")

    config_flags = agent._build_config_flags()

    assert "-c mini.yaml" in config_flags
    assert "-c agent.cost_limit=0" in config_flags
    assert "--cost-limit" not in agent.build_cli_flags()


def test_mini_swe_openai_uses_responses_model_class(tmp_path: Path):
    agent = MiniSweAgent(
        logs_dir=tmp_path,
        model_name="openai/gpt-5.5",
        reasoning_effort="xhigh",
    )

    config_flags = agent._build_config_flags()

    assert "-c model.model_class=litellm_response" in config_flags
    assert "-c model.model_kwargs.reasoning_effort=xhigh" in config_flags


def test_mini_swe_openai_behind_base_url_keeps_default_model_class(tmp_path: Path):
    agent = MiniSweAgent(
        logs_dir=tmp_path,
        model_name="openai/Qwen/Qwen3-4B:my-lora",
        extra_env={"OPENAI_BASE_URL": "https://inference.example.com/v1"},
    )

    assert "model.model_class" not in agent._build_config_flags()


@pytest.mark.parametrize("base_var", ["OPENAI_BASE_URL", "OPENAI_API_BASE"])
@pytest.mark.asyncio
async def test_mini_swe_openai_endpoint_keeps_default_model_class(
    tmp_path: Path, base_var: str
):
    url = "https://inference.example.com/v1"
    agent = MiniSweAgent(
        logs_dir=tmp_path,
        model_name="openai/custom-model",
        extra_env={base_var: url, "OPENAI_API_KEY": "test-key"},
    )
    environment = FakeEnvironment()

    await agent.run("Fix the bug", cast(BaseEnvironment, environment), AgentContext())

    call = environment.exec_calls[-1]
    assert "--model=openai/custom-model " in call["command"]
    assert "model.model_class" not in call["command"]
    assert call["env"][base_var] == url


def test_mini_swe_explicit_responses_wins_over_endpoint(tmp_path: Path):
    agent = MiniSweAgent(
        logs_dir=tmp_path,
        model_name="openai/custom-model",
        extra_env={"OPENAI_BASE_URL": "https://inference.example.com/v1"},
        model_class="litellm_response",
    )

    assert "-c model.model_class=litellm_response" in agent._build_config_flags()


@pytest.mark.parametrize(
    "options",
    [
        {"config_yaml": "model: {model_class: litellm}"},
        {"config_yaml": "model: {model_kwargs: {api_base: 'https://example.com/v1'}}"},
        {"model_kwargs": {"api_base": "https://example.com/v1"}},
    ],
)
def test_mini_swe_respects_model_configuration(tmp_path: Path, options: dict[str, Any]):
    agent = MiniSweAgent(logs_dir=tmp_path, model_name="openai/custom-model", **options)

    assert "model.model_class" not in agent._build_config_flags()


def test_mini_swe_model_class_can_be_overridden(tmp_path: Path):
    agent = MiniSweAgent(
        logs_dir=tmp_path,
        model_name="openai/gpt-5.5",
        model_class="litellm",
    )

    assert "-c model.model_class=litellm " in agent._build_config_flags()


def test_mini_swe_model_class_can_be_disabled(tmp_path: Path):
    agent = MiniSweAgent(
        logs_dir=tmp_path,
        model_name="openai/gpt-5.5",
        model_class=None,
    )

    assert "model.model_class" not in agent._build_config_flags()


def test_mini_swe_openrouter_uses_native_model_class(tmp_path: Path):
    agent = MiniSweAgent(
        logs_dir=tmp_path,
        model_name="openrouter/minimax/minimax-m2.7",
    )

    assert agent._run_model_name == "minimax/minimax-m2.7"
    assert "-c model.model_class=openrouter" in agent._build_config_flags()


def test_mini_swe_model_kwargs_pass_through_nested_values(tmp_path: Path):
    agent = MiniSweAgent(
        logs_dir=tmp_path,
        model_name="openai/gpt-5-mini",
        model_class="litellm_response_toolcall",
        model_kwargs={
            "drop_params": True,
            "reasoning": {"effort": "high", "summary": "auto"},
        },
    )

    config_flags = agent._build_config_flags()

    assert "-c model.model_class=litellm_response_toolcall" in config_flags
    assert "-c model.model_kwargs.drop_params=true" in config_flags
    assert (
        """-c model.model_kwargs.reasoning='{"effort": "high", "summary": "auto"}'"""
        in config_flags
    )


def test_mini_swe_set_cache_control_can_be_enabled(tmp_path: Path):
    agent = MiniSweAgent(
        logs_dir=tmp_path,
        model_name="openrouter/qwen/qwen3.6-plus",
        set_cache_control="default_end",
    )

    assert "-c model.set_cache_control=default_end" in agent._build_config_flags()


def test_convert_openai_responses_usage_to_atif_metrics():
    trajectory = convert_mini_swe_agent_to_atif(
        {
            "trajectory_format": "mini-swe-agent-1.1",
            "info": {
                "mini_version": "2.2.8",
                "model_stats": {"instance_cost": 0.03, "api_calls": 1},
                "config": {"model": {"model_name": "openai/gpt-5.5"}},
            },
            "messages": [
                {"role": "system", "content": "system"},
                {"role": "user", "content": "task"},
                {
                    "object": "response",
                    "model": "gpt-5.5-2026-04-23",
                    "created_at": 1_000,
                    "completed_at": 1_012,
                    "usage": {
                        "input_tokens": 100,
                        "input_tokens_details": {"cached_tokens": 25},
                        "output_tokens": 40,
                        "output_tokens_details": {"reasoning_tokens": 30},
                    },
                    "output": [
                        {
                            "type": "message",
                            "content": [
                                {
                                    "type": "output_text",
                                    "text": "I will inspect the workspace.",
                                }
                            ],
                        },
                        {
                            "type": "function_call",
                            "call_id": "call_1",
                            "name": "bash",
                            "arguments": '{"command": "pwd"}',
                        },
                    ],
                },
                {
                    "type": "function_call_output",
                    "call_id": "call_1",
                    "output": "/app\n",
                    "extra": {
                        "returncode": 0,
                        "exception_info": "",
                        "timestamp": 1_015,
                    },
                },
            ],
        },
        "session",
    )

    assert trajectory.final_metrics is not None
    assert trajectory.final_metrics.total_prompt_tokens == 100
    assert trajectory.final_metrics.total_completion_tokens == 40
    assert trajectory.final_metrics.total_cached_tokens == 25
    assert trajectory.final_metrics.total_cost_usd == 0.03
    assert trajectory.final_metrics.extra == {
        "total_reasoning_tokens": 30,
        "total_text_tokens": 10,
        "peak_context_tokens": 100,
    }

    agent_steps = [step for step in trajectory.steps if step.source == "agent"]
    assert len(agent_steps) == 1
    assert trajectory.steps[0].timestamp == "1970-01-01T00:16:40+00:00"
    assert trajectory.steps[1].timestamp == "1970-01-01T00:16:40+00:00"
    assert agent_steps[0].timestamp == "1970-01-01T00:16:55+00:00"
    assert agent_steps[0].metrics is not None
    assert agent_steps[0].metrics.prompt_tokens == 100
    assert agent_steps[0].metrics.completion_tokens == 40
    assert agent_steps[0].metrics.cached_tokens == 25
    assert agent_steps[0].metrics.cost_usd == 0.03
    assert agent_steps[0].metrics.extra is not None
    assert agent_steps[0].metrics.extra["text_tokens"] == 10
    assert agent_steps[0].message == "I will inspect the workspace."
    assert agent_steps[0].reasoning_content is None
    assert agent_steps[0].tool_calls is not None
    assert agent_steps[0].tool_calls[0].arguments == {"command": "pwd"}
    assert agent_steps[0].observation is not None
    assert "/app" in agent_steps[0].observation.results[0].content


def test_convert_chat_message_keeps_reasoning_separate_from_visible_content():
    trajectory = convert_mini_swe_agent_to_atif(
        {
            "trajectory_format": "mini-swe-agent-1.1",
            "info": {
                "mini_version": "2.2.8",
                "model_stats": {"instance_cost": 0.01, "api_calls": 1},
                "config": {"model": {"model_name": "anthropic/claude-opus-4-7"}},
            },
            "messages": [
                {"role": "system", "content": "system"},
                {"role": "user", "content": "task"},
                {
                    "role": "assistant",
                    "content": "I will create the file.",
                    "reasoning_content": "The task asks for hello.txt.",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "function": {
                                "name": "bash",
                                "arguments": '{"command": "touch hello.txt"}',
                            },
                        }
                    ],
                    "extra": {
                        "response": {
                            "usage": {
                                "prompt_tokens": 80,
                                "completion_tokens": 20,
                            }
                        }
                    },
                },
            ],
        },
        "session",
    )

    agent_steps = [step for step in trajectory.steps if step.source == "agent"]
    assert len(agent_steps) == 1
    assert agent_steps[0].message == "I will create the file."
    assert agent_steps[0].reasoning_content == "The task asks for hello.txt."


def test_convert_openrouter_byok_uses_upstream_cost_details():
    trajectory = convert_mini_swe_agent_to_atif(
        {
            "trajectory_format": "mini-swe-agent-1.1",
            "info": {
                "mini_version": "2.2.8",
                "model_stats": {"instance_cost": 0.0, "api_calls": 1},
                "config": {"model": {"model_name": "moonshotai/kimi-k2.6"}},
            },
            "messages": [
                {"role": "system", "content": "system"},
                {"role": "user", "content": "task"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "function": {
                                "name": "bash",
                                "arguments": '{"command": "pwd"}',
                            },
                        }
                    ],
                    "extra": {
                        "response": {
                            "usage": {
                                "prompt_tokens": 1000,
                                "completion_tokens": 100,
                                "cost": 0,
                                "is_byok": True,
                                "prompt_tokens_details": {
                                    "cached_tokens": 800,
                                    "cache_write_tokens": 0,
                                },
                                "cost_details": {
                                    "upstream_inference_cost": 0.00123,
                                },
                            }
                        }
                    },
                },
            ],
        },
        "session",
    )

    assert trajectory.final_metrics is not None
    assert trajectory.final_metrics.total_cost_usd == 0.00123
    agent_steps = [step for step in trajectory.steps if step.source == "agent"]
    assert agent_steps[0].metrics is not None
    assert agent_steps[0].metrics.cost_usd == 0.00123


@pytest.mark.parametrize(
    "response",
    [
        {
            "object": "chat.completion",
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "Answer without a tool call",
                        "reasoning_content": "Rejected response reasoning",
                    }
                }
            ],
        },
        {
            "object": "response",
            "output": [
                {
                    "type": "message",
                    "content": [{"text": "Answer without a tool call"}],
                },
                {
                    "type": "reasoning",
                    "summary": [{"text": "Rejected response reasoning"}],
                },
            ],
        },
    ],
)
def test_format_feedback_retains_rejected_response_as_its_own_step(response):
    usage = {
        "prompt_tokens": 100,
        "completion_tokens": 40,
        "prompt_tokens_details": {"cached_tokens": 25},
        "completion_tokens_details": {"reasoning_tokens": 30},
        "cost": 0.01,
    }
    native = {
        "messages": [
            {"role": "system", "content": "system"},
            {"role": "user", "content": "task"},
            {"role": "assistant", "content": "Earlier response"},
            {"role": "tool", "content": "Earlier result"},
            {
                "role": "user",
                "content": "Every response must include a tool call",
                "extra": {
                    "interrupt_type": "FormatError",
                    "response": {**response, "usage": usage},
                },
            },
            {"role": "assistant", "content": "Next response"},
        ],
    }

    trajectory = convert_mini_swe_agent_to_atif(native, "session")

    agents = [step for step in trajectory.steps if step.source == "agent"]
    assert [step.message for step in agents] == [
        "Earlier response",
        "Answer without a tool call",
        "Next response",
    ]
    assert [result.content for result in agents[0].observation.results] == [
        "Earlier result"
    ]
    rejected = agents[1]
    assert rejected.reasoning_content == "Rejected response reasoning"
    assert rejected.tool_calls is None
    assert rejected.llm_call_count == 1
    assert [result.content for result in rejected.observation.results] == [
        "Every response must include a tool call"
    ]
    assert rejected.metrics.prompt_tokens == 100
    assert rejected.metrics.completion_tokens == 40
    assert rejected.metrics.cached_tokens == 25
    assert rejected.metrics.cost_usd == 0.01
    assert trajectory.final_metrics.total_prompt_tokens is None
    assert trajectory.final_metrics.total_completion_tokens is None
    assert trajectory.final_metrics.total_cached_tokens is None
    assert trajectory.final_metrics.total_cost_usd is None
    assert rejected.metrics.extra["completion_tokens_details"]["reasoning_tokens"] == 30
    assert native["messages"][4]["role"] == "user"


@pytest.mark.parametrize(
    "usage, expected",
    [
        (None, (None, None, None, None, None)),
        ({}, (None, None, None, None, None)),
        ({"prompt_tokens": 100}, (100, None, None, None, None)),
        ({"completion_tokens": 40}, (None, 40, None, None, None)),
        ({"prompt_tokens_details": {"cached_tokens": 0}}, (None, None, 0, None, None)),
        (
            {"completion_tokens_details": {"reasoning_tokens": 0}},
            (None, None, None, 0, None),
        ),
        (
            {
                "completion_tokens": 40,
                "completion_tokens_details": {"reasoning_tokens": 0},
            },
            (None, 40, None, 0, 40),
        ),
        (
            {
                "prompt_tokens": None,
                "completion_tokens": None,
                "prompt_tokens_details": {"cached_tokens": None},
                "completion_tokens_details": {"reasoning_tokens": None},
            },
            (None, None, None, None, None),
        ),
        (
            {
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "prompt_tokens_details": {"cached_tokens": 0},
                "completion_tokens_details": {"reasoning_tokens": 0},
            },
            (0, 0, 0, 0, 0),
        ),
    ],
)
def test_usage_presence_is_preserved_in_steps_and_totals(usage, expected):
    trajectory = convert_mini_swe_agent_to_atif(
        {
            "messages": [
                {
                    "role": "assistant",
                    "content": "answer",
                    "extra": {"response": {"usage": usage}},
                }
            ]
        },
        "session",
    )

    step = trajectory.steps[0]
    metrics = step.metrics.model_dump() if step.metrics else {}
    extra = metrics.get("extra") or {}
    assert (
        metrics.get("prompt_tokens"),
        metrics.get("completion_tokens"),
        metrics.get("cached_tokens"),
        extra.get("completion_tokens_details", {}).get("reasoning_tokens"),
        extra.get("text_tokens"),
    ) == expected
    final = trajectory.final_metrics
    assert (
        final.total_prompt_tokens,
        final.total_completion_tokens,
        final.total_cached_tokens,
        (final.extra or {}).get("total_reasoning_tokens"),
        (final.extra or {}).get("total_text_tokens"),
    ) == expected
    assert step.llm_call_count == final.total_steps == 1


@pytest.mark.parametrize("response", [{}, {"usage": None}, {"usage": {}}])
def test_captured_response_does_not_fall_back_to_unrelated_usage(response):
    trajectory = convert_mini_swe_agent_to_atif(
        {
            "messages": [
                {
                    "role": "assistant",
                    "content": "answer",
                    "extra": {"response": response},
                    "usage": {"prompt_tokens": 100, "completion_tokens": 40},
                }
            ]
        },
        "session",
    )

    assert trajectory.final_metrics.total_prompt_tokens is None
    assert trajectory.final_metrics.total_completion_tokens is None


def test_explicit_zero_does_not_fall_back_to_an_alias():
    trajectory = convert_mini_swe_agent_to_atif(
        {
            "messages": [
                {
                    "role": "assistant",
                    "content": "answer",
                    "usage": {
                        "prompt_tokens": 0,
                        "input_tokens": 100,
                        "completion_tokens": 0,
                        "output_tokens": 40,
                        "prompt_tokens_details": {"cached_tokens": 0},
                        "cache_read_input_tokens": 25,
                    },
                }
            ]
        },
        "session",
    )

    metrics = trajectory.steps[0].metrics
    assert (
        metrics.prompt_tokens,
        metrics.completion_tokens,
        metrics.cached_tokens,
    ) == (0, 0, 0)


@pytest.mark.parametrize("missing_first", [False, True])
def test_mixed_usage_keeps_only_complete_totals(missing_first):
    complete = {
        "input_tokens": 100,
        "output_tokens": 40,
        "input_tokens_details": {"cached_tokens": 25},
        "output_tokens_details": {"reasoning_tokens": 30},
    }
    partial = {**complete, "output_tokens": None, "output_tokens_details": {}}
    usages = [partial, complete] if missing_first else [complete, partial]
    trajectory = convert_mini_swe_agent_to_atif(
        {
            "messages": [
                {"role": "assistant", "content": "answer", "usage": usages[0]},
                {"role": "tool", "content": "result", "usage": complete},
                {"role": "assistant", "content": "answer", "usage": usages[1]},
            ]
        },
        "session",
    )

    final = trajectory.final_metrics
    assert final.total_prompt_tokens == 200
    assert final.total_cached_tokens == 50
    assert final.total_completion_tokens is None
    assert final.extra.get("total_reasoning_tokens") is None
    assert final.extra.get("total_text_tokens") is None
    assert final.total_steps == 2
    assert [step.llm_call_count for step in trajectory.steps] == [1, 1]
    assert trajectory.steps[0].observation.results[0].content == "result"


@pytest.mark.parametrize(
    "usage",
    [{"cost": 0}, {"cost_details": {"upstream_inference_cost": 0}}],
)
def test_explicit_zero_cost_survives_conversion(usage):
    trajectory = convert_mini_swe_agent_to_atif(
        {"messages": [{"role": "assistant", "content": "answer", "usage": usage}]},
        "session",
    )

    assert trajectory.steps[0].metrics.cost_usd == 0
    assert trajectory.final_metrics.total_cost_usd == 0
    assert trajectory.final_metrics.total_prompt_tokens is None


@pytest.mark.parametrize("cost, expected", [(0, 0), (None, None), (-1, None)])
def test_run_cost_presence_survives_conversion(cost, expected):
    trajectory = convert_mini_swe_agent_to_atif(
        {
            "info": {"model_stats": {"instance_cost": cost}},
            "messages": [{"role": "assistant", "content": "answer"}],
        },
        "session",
    )

    assert trajectory.final_metrics.total_cost_usd == expected
    assert trajectory.final_metrics.total_prompt_tokens is None
