"""
LLMTestTrainer — single-pass test runner for LLM-as-controller agents.

Inherits SumoDirectTrainer and overrides run() to:
  - skip all RL training (no replay buffer, no target-net updates)
  - run one test episode with action_interval=1 (per-second decisions)
  - log the same metrics as SumoDirectTrainer for head-to-head comparison

Registered as "llm_tsc" in the trainer and task registries.
"""

import datetime
import json
import os
import time

import numpy as np

from common.registry import Registry
from trainer.sumo_trainer import SumoDirectTrainer


@Registry.register_trainer("llm_tsc")
class LLMTestTrainer(SumoDirectTrainer):
    """
    Test-only trainer for LLM-as-controller.
    No episode loop, no training, no epsilon. Single greedy test run.
    """

    def __init__(self, logger, config, gpu=0, cpu=False, name="llm_tsc"):
        # Call super with the same signature
        super().__init__(logger=logger, config=config, gpu=gpu, cpu=cpu, name=name)
        # Override action_interval to 1 so get_action() is called every second
        # and the agent's remaining_duration caching works at 1s granularity.
        self.action_interval = 1

    def run(self):
        self.create_world()
        self.create_agents()
        self.create_metrics()
        self.create_env()

        self.logger.info("[LLMTestTrainer] single test episode start")
        t0 = time.time()

        self._run_episode(
            self.env_train,
            self.agents_train,
            self.metric_train,
            total_steps=0,
            train=False,
            episode=0,
        )

        md = self.metric_train.metric_dict()
        elapsed = time.time() - t0

        # Summarise diagnostic counters from agent
        agent = self.agent_train
        parse_failures = getattr(agent, 'parse_failures', 'N/A')
        llm_calls      = getattr(agent, 'llm_calls', 'N/A')
        step_count     = getattr(agent, '_step_count', 'N/A')
        safety_overrides = getattr(agent, 'safety_overrides', 'N/A')
        phase_action_counts = getattr(agent, 'phase_action_counts', None)
        if phase_action_counts is not None:
            phase_action_counts = [int(x) for x in phase_action_counts.tolist()]
        duration_sum = float(getattr(agent, 'duration_sum', 0.0))
        action_count = sum(phase_action_counts) if phase_action_counts else 0
        avg_duration = duration_sum / action_count if action_count > 0 else 0.0

        self.logger.info(
            f"[LLMTestTrainer] RESULT | "
            f"vATT={md['travel_time']:.1f}s | vMWT={md['max_single_wait']:.1f}s | "
            f"pATT={md['ped_wait_mean']:.1f}s | pMWT={md['ped_wait_max']:.1f}s | "
            f"t={elapsed:.1f}s | "
            f"llm_calls={llm_calls} | parse_failures={parse_failures} | "
            f"safety_overrides={safety_overrides} | "
            f"sim_steps={step_count}"
        )

        self._append_jsonl(
            source   = "llm_test",
            step     = 0,
            metric_obj = self.metric_train,
            extra    = {
                "llm_calls":      llm_calls,
                "parse_failures": parse_failures,
                "safety_overrides": safety_overrides,
                "phase_action_counts": phase_action_counts,
                "avg_duration": avg_duration,
                "sim_steps":      step_count,
                "elapsed_sec":    elapsed,
            },
        )
        self.logger.info(
            f"[LLMTestTrainer] done. Metrics -> {self.metric_jsonl_path}")
