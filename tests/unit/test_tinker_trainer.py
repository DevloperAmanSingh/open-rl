import asyncio
import json
import re
from types import SimpleNamespace

import pytest

tinker = pytest.importorskip("tinker")

from tinker_cookbook import model_info  # noqa: E402

from open_rl.env.agent import BASH_TOOL  # noqa: E402
from open_rl.trainer.base import ContextLengthError  # noqa: E402
from open_rl.trainer.tinker import TinkerTrainer, build_datums  # noqa: E402
from open_rl.types import Rollout, TrainSample, Turn  # noqa: E402

RENDERER = model_info.get_default_renderer("Qwen/Qwen3.5-4B")
MESSAGES = [{"role": "system", "content": "Use bash."}, {"role": "user", "content": "Fix it."}]
TOOL_CALL = (
    "I should look first.</think>\n\nListing the files.\n\n<tool_call>\n<function=bash>\n"
    "<parameter=command>\nls /app\n</parameter>\n</function>\n</tool_call><|im_end|>"
)


SPECIALS = ["<|im_end|>", "</think>", "<tool_call>", "</tool_call>"]


def encode(text: str) -> list[int]:
    """Tokenize text that contains special tokens such as <|im_end|>."""
    tokenizer = RENDERER.tokenizer
    ids: list[int] = []
    for piece in filter(None, re.split("(" + "|".join(map(re.escape, SPECIALS)) + ")", text)):
        if piece in SPECIALS:
            ids.append(tokenizer.encode_special(piece))
        else:
            ids += tokenizer.encode_ordinary(piece)
    return ids


async def done(value):
    return value


class FakeSamplingClient:
    def __init__(self, text: str, stop_reason: str = "stop") -> None:
        self.tokens, self.stop_reason, self.requests = encode(text), stop_reason, []

    async def sample_async(self, prompt, num_samples, sampling_params):
        self.requests.append((prompt, sampling_params))
        logprobs = [-0.25] * len(self.tokens)
        sequence = SimpleNamespace(
            tokens=self.tokens, logprobs=logprobs, stop_reason=self.stop_reason
        )
        return SimpleNamespace(sequences=[sequence])


class FakeTrainingClient:
    """Echoes the sampled log-probabilities back, as a trainer whose weights have not moved."""

    def __init__(self) -> None:
        self.calls: list = []
        self.new_sampler = FakeSamplingClient("unused")

    async def forward_backward_async(self, datums, loss_fn):
        self.calls.append(("forward_backward", datums, loss_fn))
        outputs = [{"logprobs": datum.loss_fn_inputs["logprobs"]} for datum in datums]
        return done(SimpleNamespace(loss_fn_outputs=outputs, metrics={"loss:sum": 1.5}))

    async def optim_step_async(self, adam_params):
        self.calls.append(("optim_step", adam_params))
        return done(None)

    async def save_weights_and_get_sampling_client_async(self):
        return self.new_sampler

    async def save_state_async(self, name):
        self.calls.append(("save_state", name))
        return done(SimpleNamespace(path=f"tinker://run/weights/{name}"))

    async def save_weights_for_sampler_async(self, name):
        return done(SimpleNamespace(path=f"tinker://run/sampler_weights/{name}"))


def trainer(sampler, training_client=None, context_window=4096) -> TinkerTrainer:
    return TinkerTrainer(training_client, sampler, RENDERER, context_window, learning_rate=1e-5)


def sample(sampler, **kwargs):
    policy = trainer(sampler, **kwargs)
    return asyncio.run(policy.sample(MESSAGES, [BASH_TOOL], max_tokens=512, temperature=1.0))


def test_sample_returns_the_tokens_and_the_parsed_tool_call():
    sampler = FakeSamplingClient(TOOL_CALL)
    result = sample(sampler)
    prompt, params = sampler.requests[0]
    assert result.turn.prompt_ids == tuple(prompt.to_ints())
    assert result.turn.action_ids == tuple(sampler.tokens)
    assert result.turn.action_logprobs == (-0.25,) * len(sampler.tokens)
    assert (result.turn.finish_reason, result.turn.policy_version) == ("stop", 0)
    assert (params.max_tokens, params.temperature) == (512, 1.0)
    assert "ls /app" not in RENDERER.tokenizer.decode(list(result.turn.prompt_ids))
    [call] = result.message["tool_calls"]
    assert call["function"]["name"] == "bash"
    assert json.loads(call["function"]["arguments"]) == {"command": "ls /app"}
    assert result.parse_error is None


def test_a_reply_without_a_tool_call_has_none():
    result = sample(FakeSamplingClient("Easy.</think>\n\nAll done.<|im_end|>"))
    assert result.message["content"] == "All done."
    assert not result.message.get("tool_calls") and result.parse_error is None


def test_a_cut_off_reply_is_marked_length_and_not_parsed():
    result = sample(FakeSamplingClient("I should look", stop_reason="length"))
    assert result.turn.finish_reason == "length"
    assert (result.message["content"], result.parse_error) == ("I should look", None)


def test_a_reply_that_does_not_parse_reports_the_error():
    result = sample(FakeSamplingClient("I should look"))  # stopped, but has no end token
    assert result.parse_error and result.message["content"] == "I should look"


def test_max_tokens_shrinks_to_fit_the_context_then_raises():
    sampler = FakeSamplingClient(TOOL_CALL)
    prompt_length = len(sample(sampler).turn.prompt_ids)
    sample(sampler, context_window=prompt_length + 7)
    assert sampler.requests[-1][1].max_tokens == 7
    with pytest.raises(ContextLengthError):
        sample(sampler, context_window=prompt_length)


def rollout(*turns: Turn) -> Rollout:
    return Rollout("task", turns, reward=1.0, stop_reason="done")


def test_datums_are_shifted_by_one_and_only_written_tokens_get_advantage():
    turn = Turn((10, 11, 12), (13, 14), (-0.5, -0.7), "stop", 0)
    [datum] = build_datums([TrainSample(rollout(turn), advantage=0.5)])
    inputs = {name: tensor.tolist() for name, tensor in datum.loss_fn_inputs.items()}
    assert datum.model_input.to_ints() == [10, 11, 12, 13]
    assert inputs["target_tokens"] == [11, 12, 13, 14]
    assert inputs["mask"] == [0, 0, 1, 1]
    assert inputs["advantages"] == [0, 0, 0.5, 0.5]
    assert inputs["logprobs"] == pytest.approx([0, 0, -0.5, -0.7])


def test_train_step_updates_once_and_moves_to_the_next_version():
    training_client = FakeTrainingClient()
    policy = trainer(FakeSamplingClient(TOOL_CALL), training_client)
    turn = Turn((10, 11, 12), (13, 14), (-0.5, -0.7), "stop", 0)
    samples = [TrainSample(rollout(turn), 0.5), TrainSample(rollout(turn), -0.5)]

    metrics = asyncio.run(policy.train_step(samples))

    assert [call[0] for call in training_client.calls] == ["forward_backward", "optim_step"]
    assert training_client.calls[0][2] == "importance_sampling"
    assert training_client.calls[1][1].learning_rate == 1e-5
    assert metrics["kl_sample_train"] == pytest.approx(0.0)
    assert (metrics["sequences"], metrics["trained_tokens"], metrics["loss:sum"]) == (2, 4, 1.5)
    # Replies now come from the new weights and say so.
    assert policy.policy_version == 1
    training_client.new_sampler.tokens = encode(TOOL_CALL)
    after = asyncio.run(policy.sample(MESSAGES, [BASH_TOOL], max_tokens=64, temperature=1.0))
    assert after.turn.policy_version == 1 and len(training_client.new_sampler.requests) == 1


def test_train_step_refuses_an_empty_batch():
    with pytest.raises(ValueError):
        asyncio.run(trainer(FakeSamplingClient(TOOL_CALL), FakeTrainingClient()).train_step([]))


def test_save_keeps_the_state_and_returns_the_path_a_policy_loads():
    training_client = FakeTrainingClient()
    policy = trainer(FakeSamplingClient(TOOL_CALL), training_client)
    assert asyncio.run(policy.save("step-1")) == "tinker://run/sampler_weights/step-1"
    assert training_client.calls == [("save_state", "step-1")]
