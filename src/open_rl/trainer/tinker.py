"""Policy and trainer backed by Tinker, which holds the model and runs sampling and updates.

Needs the `tinker` extra (uv sync --extra tinker) and TINKER_API_KEY in the environment.
"""

from typing import Any

import numpy as np
import tinker
from tinker_cookbook import model_info
from tml_renderers import chat
from tml_renderers import tinker as tml_tinker
from tml_renderers.parse_errors import ParseError

from open_rl.trainer.base import ContextLengthError, Sample
from open_rl.trainer.sequences import rollout_sequences
from open_rl.types import Message, Tool, TrainSample, Turn


def build_datums(samples: list[TrainSample]) -> list[tinker.Datum]:
    """One datum per token sequence, shaped for Tinker's importance_sampling loss.

    The model reads tokens[:-1] and is scored on tokens[1:], so every per-token list
    drops its first entry.
    """
    datums = []
    for sample in samples:
        for sequence in rollout_sequences(sample.rollout):
            advantages = [sample.advantage * trains for trains in sequence.mask]
            datums.append(
                tinker.Datum(
                    model_input=tinker.ModelInput.from_ints(sequence.token_ids[:-1]),
                    loss_fn_inputs={
                        "target_tokens": _tensor(sequence.token_ids[1:], np.int64),
                        "logprobs": _tensor(sequence.logprobs[1:], np.float32),
                        "advantages": _tensor(advantages[1:], np.float32),
                        "mask": _tensor(sequence.mask[1:], np.float32),
                    },
                )
            )
    return datums


def _tensor(values: list, dtype: type) -> tinker.TensorData:
    return tinker.TensorData.from_numpy(np.array(values, dtype=dtype))


async def _context_window(service: tinker.ServiceClient, model_name: str) -> int:
    capabilities = await service.get_server_capabilities_async()
    windows = {m.model_name: m.max_context_length for m in capabilities.supported_models}
    if windows.get(model_name) is None:
        raise ValueError(f"Tinker lists no context length for {model_name}. Pass one.")
    return windows[model_name]


class TinkerPolicy:
    """Samples from a model on Tinker. The weights never change."""

    def __init__(
        self, sampling_client: tinker.SamplingClient, renderer: Any, context_window: int
    ) -> None:
        self._renderer = renderer
        self._context_window = context_window
        # Replaced together after each update, so a reply is always stamped with the
        # version of the weights that wrote it.
        self._sampler: tuple[tinker.SamplingClient, int] = (sampling_client, 0)

    @classmethod
    async def create(
        cls, model_name: str, *, checkpoint: str | None = None, context_window: int | None = None
    ) -> "TinkerPolicy":
        """Sample from model_name, or from a checkpoint of it that Trainer.save returned."""
        service = tinker.ServiceClient()
        if checkpoint is None:
            sampling_client = await service.create_sampling_client(base_model=model_name)
        else:
            sampling_client = await service.create_sampling_client(model_path=checkpoint)
        return cls(
            sampling_client,
            model_info.get_default_renderer(model_name),
            context_window or await _context_window(service, model_name),
        )

    @property
    def policy_version(self) -> int:
        return self._sampler[1]

    async def sample(
        self, messages: list[Message], tools: list[Tool], *, max_tokens: int, temperature: float
    ) -> Sample:
        sampling_client, version = self._sampler
        spans, parser = self._renderer.render_for_completion(
            chat.MessageList.from_openai_chat_dicts(messages, tools=tools)
        )
        prompt = tml_tinker.token_spans_to_tinker_model_input(spans)
        max_tokens = min(max_tokens, self._context_window - prompt.length)
        if max_tokens <= 0:
            raise ContextLengthError
        response = await sampling_client.sample_async(
            prompt=prompt,
            num_samples=1,
            sampling_params=tinker.SamplingParams(
                max_tokens=max_tokens, temperature=temperature, stop=self._renderer.stop()
            ),
        )
        sequence = response.sequences[0]
        if sequence.logprobs is None:
            raise RuntimeError("Tinker returned a sample without log-probabilities")
        finish_reason = "stop" if sequence.stop_reason == "stop" else "length"
        turn = Turn(
            prompt_ids=tuple(prompt.to_ints()),
            action_ids=tuple(sequence.tokens),
            action_logprobs=tuple(sequence.logprobs),
            finish_reason=finish_reason,
            policy_version=version,
        )

        raw: Message = {
            "role": "assistant",
            "content": self._renderer.tokenizer.decode(sequence.tokens),
        }
        if finish_reason == "length":
            return Sample(turn, raw)
        try:
            parsed = chat.MessageList(parser.parse_tokens(sequence.tokens).messages)
            [message] = parsed.to_openai_chat_dicts()
        except (ParseError, ValueError) as error:
            return Sample(turn, raw, parse_error=str(error))
        return Sample(turn, message)


class TinkerTrainer(TinkerPolicy):
    """A TinkerPolicy that also trains a LoRA adapter on the model."""

    def __init__(
        self,
        training_client: tinker.TrainingClient,
        sampling_client: tinker.SamplingClient,
        renderer: Any,
        context_window: int,
        learning_rate: float,
    ) -> None:
        super().__init__(sampling_client, renderer, context_window)
        self._training_client = training_client
        self._learning_rate = learning_rate

    @classmethod
    async def create(
        cls,
        model_name: str,
        *,
        lora_rank: int = 32,
        learning_rate: float = 1e-5,
        context_window: int | None = None,
    ) -> "TinkerTrainer":
        """Start a LoRA training run on model_name. context_window is looked up if not given."""
        service = tinker.ServiceClient()
        context_window = context_window or await _context_window(service, model_name)
        training_client = await service.create_lora_training_client_async(
            base_model=model_name, rank=lora_rank
        )
        sampling_client = await training_client.save_weights_and_get_sampling_client_async()
        renderer = model_info.get_default_renderer(model_name)
        return cls(training_client, sampling_client, renderer, context_window, learning_rate)

    async def train_step(self, samples: list[TrainSample]) -> dict[str, float]:
        datums = build_datums(samples)
        if not datums:
            raise ValueError("Nothing to train on: no sample has a token the model wrote")
        # Both requests are sent before either is awaited, so Tinker runs them back to back.
        forward_backward = await self._training_client.forward_backward_async(
            datums, "importance_sampling"
        )
        optim_step = await self._training_client.optim_step_async(
            adam_params=tinker.AdamParams(
                learning_rate=self._learning_rate, beta1=0.9, beta2=0.95, eps=1e-8
            )
        )
        result = await forward_backward
        await optim_step

        sampling_client = await self._training_client.save_weights_and_get_sampling_client_async()
        self._sampler = (sampling_client, self.policy_version + 1)

        # How far the trainer's log-probabilities are from the ones recorded at sampling
        # time, on the tokens the model wrote. Near 0 on fresh rollouts, or the tokens the
        # trainer sees are not the tokens the model saw.
        differences = []
        for datum, output in zip(datums, result.loss_fn_outputs, strict=True):
            mask = datum.loss_fn_inputs["mask"].to_numpy() > 0
            sampled = datum.loss_fn_inputs["logprobs"].to_numpy()
            differences.append((sampled - output["logprobs"].to_numpy())[mask])
        trained = np.concatenate(differences)
        return {
            **result.metrics,
            "sequences": float(len(datums)),
            "trained_tokens": float(len(trained)),
            "kl_sample_train": float(trained.mean()),
            "policy_version": float(self.policy_version),
        }

    async def save(self, name: str) -> str:
        # The state is what a later training run resumes from. The sampler weights are
        # what a policy loads, so that is the path handed back.
        state = await self._training_client.save_state_async(name)
        sampler = await self._training_client.save_weights_for_sampler_async(name)
        await state
        return (await sampler).path
