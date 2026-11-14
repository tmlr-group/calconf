"""Stateful online stopping for the vLLM 0.13 V1 logits-processor API."""

import math
from collections import defaultdict

import torch
from vllm.v1.sample.logits_processor import LogitsProcessor, MoveDirectionality

from .core import SlidingWindow


class CalConfLogitsProcessor(LogitsProcessor):
    def __init__(self, vllm_config, device, is_pin_memory):
        self.requests = {}

    def is_argmax_invariant(self):
        return False

    def update_state(self, batch_update):
        if batch_update is None:
            return
        # vLLM may reuse an index in a single update: remove before add.
        for index in batch_update.removed:
            self.requests.pop(index, None)
        for index, params, _prompt_ids, output_ids in batch_update.added:
            args = params.extra_args or {}
            if "conf_threshold" not in args:
                self.requests.pop(index, None)
                continue
            if output_ids:
                raise RuntimeError(
                    "Cannot resume CalConf after KV-cache preemption: prefix "
                    "logits are unavailable. Reduce max_num_seqs or batch size."
                )
            topk, eos = args["conf_topk"], args["eos_token_id"]
            window = SlidingWindow(
                args["conf_group_size"], args["conf_threshold"], args.get("token_weights")
            )
            self.requests[index] = {
                "window": window,
                "topk": topk,
                "eos": eos,
                "output_ids": output_ids,
                "previous_confidence": None,
                "processed": 0,
            }
        for source, target, direction in batch_update.moved:
            left = self.requests.pop(source, None)
            right = self.requests.pop(target, None)
            if left is not None:
                self.requests[target] = left
            if right is not None and direction == MoveDirectionality.SWAP:
                self.requests[source] = right

    def apply(self, logits):
        groups = defaultdict(list)
        for index, state in self.requests.items():
            groups[state["topk"]].append((index, state))
        for topk, group in groups.items():
            group.sort(key=lambda entry: entry[0])
            indices = [index for index, _ in group]
            start = indices[0]
            block = (
                logits[start : start + len(indices)]
                if indices == list(range(start, start + len(indices)))
                else logits[indices]
            )
            # Compute stable FP32 log probabilities.
            logprobs = torch.log_softmax(block, dim=-1, dtype=torch.float32)
            # vLLM 0.13 returns raw logprobs computed before this processor.
            # Use the same Python reduction as replay-based stop classification.
            top_logprobs = logprobs.topk(topk, dim=-1).values.tolist()
            for (index, state), values in zip(group, top_logprobs):
                confidence = -math.fsum(values) / topk
                output_ids = state["output_ids"]
                previous = state["previous_confidence"]
                expected = 0 if previous is None else state["processed"] + 1
                if len(output_ids) != expected:
                    raise RuntimeError(
                        "CalConf expects one sampled token per step; "
                        "speculative decoding and resumed requests are unsupported"
                    )
                if previous is not None:
                    state["window"].update(output_ids[-1], previous)
                    state["processed"] += 1
                state["previous_confidence"] = confidence
                if state["window"].stopped:
                    # A zero EOS logit also works if an earlier processor masked EOS.
                    logits[index].fill_(-math.inf)
                    logits[index, state["eos"]] = 0.0
        return logits
