# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest

from vllm_openvino.worker_v1.openvino_model_runner_v1 import (
    OpenVINOModelRunnerV1)


@pytest.mark.parametrize(
    "num_computed_tokens, num_scheduled_tokens",
    [
        (0, 3),  # prompt
        (0, 2),  # first chunk of a prompt
        (3, 1),  # decode
        (0, 13),  # preempted and resumed: prompt and output in one step
        (0, 5),  # resumed, first chunk ends inside the output
        (2, 1),  # resumed, chunk ends with the prompt
        (2, 11),  # resumed after a prefix cache hit
        (5, 8),  # resumed, last chunk
    ])
def test_scheduled_tokens_cross_prompt_and_output(num_computed_tokens,
                                                  num_scheduled_tokens):
    prompt, output = [1, 2, 3], list(range(10, 20))
    runner = object.__new__(OpenVINOModelRunnerV1)
    runner.input_batch = SimpleNamespace(req_ids=["0"])
    runner.requests = {
        "0":
        SimpleNamespace(block_ids=([0], ),
                        num_computed_tokens=num_computed_tokens,
                        prompt_token_ids=list(prompt),
                        output_token_ids=list(output))
    }

    model_input = runner._prepare_model_input(
        SimpleNamespace(num_scheduled_tokens={"0": num_scheduled_tokens}))

    end = num_computed_tokens + num_scheduled_tokens
    assert model_input.input_tokens.data.tolist() == (
        prompt + output)[num_computed_tokens:end]
    assert model_input.input_positions.data.tolist() == list(
        range(num_computed_tokens, end))
    assert runner.requests["0"].prompt_token_ids == prompt
