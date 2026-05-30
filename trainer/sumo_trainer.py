"""
SumoDirectTrainer - shared SUMO test-run base for LLM-as-controller.

Builds the SUMO world / agents / metrics / env and runs a single greedy test
episode. No RL training: all policy decisions come from the LLM controller.
LLMTestTrainer (trainer/llm_test_runner.py) subclasses this and provides run().
"""

import datetime
import json
import os

import numpy as np

from common.metrics import Metrics
from common.registry import Registry
from environment import TSCEnv
from trainer.base_trainer import BaseTrainer


@Registry.register_trainer("sumo_direct")
class SumoDirectTrainer(BaseTrainer):
    def __init__(self, logger, config, gpu=0, cpu=False, name="sumo_direct"):
        super().__init__(logger=logger, gpu=gpu, cpu=cpu, name=name)
        self.config = config

        param = Registry.mapping["trainer_mapping"]["setting"].param
        lparam = Registry.mapping["logger_mapping"]["setting"].param

        self.test_steps = param["test_steps"]
        self.action_interval = param["action_interval"]
        self.yellow_time = param["yellow_length"]
        self.test_network = param.get("test_network", "")

        self.root_path = Registry.mapping["logger_mapping"]["path"].path
        self.metrics_dir = os.path.join(self.root_path, "Metrics")
        os.makedirs(self.metrics_dir, exist_ok=True)

        self.metric_jsonl_path = os.path.join(
            self.metrics_dir, self._log_basename() + "_METRICS.jsonl")
        self._last_episode_obs = None
        self._last_episode_phase = None
        # alpha time-series collected during the test episode
        # shape after episode: list[T] of np.ndarray(N,)
        self._episode_alpha_steps: list = []

    def _log_basename(self) -> str:
        for handler in reversed(self.logger.handlers):
            filename = getattr(handler, "baseFilename", None)
            if filename:
                base = os.path.basename(filename)
                for suffix in ("_BRF.log", "_DTL.log", "_ACT.log", ".log"):
                    if base.endswith(suffix):
                        return base[:-len(suffix)]
                return os.path.splitext(base)[0]
        return datetime.datetime.now().strftime("%Y_%m_%d-%H_%M_%S")

    # World / agent / env -------------------------------------------------

    def _build_sumo_world(self, cfg_path: str):
        cmd = Registry.mapping["command_mapping"]["setting"].param
        return Registry.mapping["world_mapping"]["sumo"](
            cfg_path, interface=cmd.get("interface", "libsumo"))

    @staticmethod
    def _cfg_path(network_name: str) -> str:
        return os.path.join("configs", "sim", f"{network_name}.cfg")

    @staticmethod
    def _close_world_if_active(world):
        if getattr(world, "run", 0) == 0:
            return
        try:
            world.eng.close()
        except Exception:
            pass
        world.run = 0

    def create_world(self):
        cmd = Registry.mapping["command_mapping"]["setting"].param
        train_net = cmd["network"]
        test_net = self.test_network or train_net

        self.logger.info(f"[SumoDirectTrainer] train network: {train_net}")
        self.logger.info(f"[SumoDirectTrainer] test  network: {test_net}")

        self.world_train = self._build_sumo_world(self.path)
        if test_net != train_net:
            self.world_test = self._build_sumo_world(self._cfg_path(test_net))
        else:
            self.world_test = self.world_train

    def create_agents(self):
        agent_name = Registry.mapping["model_mapping"]["setting"].param["name"]
        agent_class = Registry.mapping["model_mapping"][agent_name]

        self.agent_train = agent_class(self.world_train, 0)
        self.agents_train = [self.agent_train]
        num_train = int(len(self.world_train.intersection_ids) / self.agent_train.sub_agents)
        for i in range(1, num_train):
            self.agents_train.append(
                agent_class(self.world_train, i, shared_agent=self.agent_train))

        if self.world_test is not self.world_train:
            self.agent_test = agent_class(
                self.world_test, 0, shared_agent=self.agent_train)
            self.agents_test = [self.agent_test]
            num_test = int(len(self.world_test.intersection_ids) / self.agent_test.sub_agents)
            for i in range(1, num_test):
                self.agents_test.append(
                    agent_class(self.world_test, i, shared_agent=self.agent_train))
        else:
            self.agent_test = self.agent_train
            self.agents_test = self.agents_train

    def create_metrics(self):
        cmd = Registry.mapping["command_mapping"]["setting"].param
        param = Registry.mapping["trainer_mapping"]["setting"].param
        if cmd.get("delay_type", "apx") == "apx":
            lane_metrics = ["rewards", "queue", "delay"]
            world_metrics = ["real avg travel time", "throughput"]
        else:
            lane_metrics = ["rewards", "queue"]
            world_metrics = ["delay", "real avg travel time", "throughput"]

        wait_threshold = param.get("single_wait_threshold_sec", 120.0)
        self.metric_train = Metrics(
            lane_metrics, world_metrics, self.world_train, self.agents_train,
            wait_threshold_sec=wait_threshold)
        if self.world_test is not self.world_train:
            self.metric_test = Metrics(
                lane_metrics, world_metrics, self.world_test, self.agents_test,
                wait_threshold_sec=wait_threshold)
        else:
            self.metric_test = self.metric_train

    def create_env(self):
        self.env_train = TSCEnv(
            self.world_train, self.agents_train, self.metric_train)
        if self.world_test is not self.world_train:
            self.env_test = TSCEnv(
                self.world_test, self.agents_test, self.metric_test)
        else:
            self.env_test = self.env_train

    # JSONL logging -------------------------------------------------------

    def _scenario_fields(self) -> dict:
        cmd = Registry.mapping["command_mapping"]["setting"].param
        wparam = getattr(
            Registry.mapping["world_mapping"].get("setting"), "param", {}) or {}
        model = Registry.mapping["model_mapping"]["setting"].param
        network = cmd.get("network", "")
        static_cfg_path = os.path.join("configs", "sim", f"{network}.cfg")
        # logger.py copies the cfg to output_data/.../runtime_cfg/... and stores
        # that path under "config_path"; prefer it so we record what actually
        # ran, falling back to the static configs/sim/<network>.cfg.
        runtime_cfg_path = wparam.get("config_path", static_cfg_path)
        return {
            "algorithm": model.get("name", ""),
            "roadnet_name": wparam.get("roadnet_name", ""),
            "scenario_id": wparam.get("scenario_id", network),
            "weather_type": wparam.get("weather_type", ""),
            "weather_intensity": wparam.get("weather_intensity", ""),
            "weather_vehicle_params": wparam.get("weather_vehicle_params", {}),
            "ped_enabled": wparam.get("ped_enabled", ""),
            "ped_flow_level": wparam.get("ped_flow_level", ""),
            "ped_flow_period": wparam.get("ped_flow_period", ""),
            "seed": cmd.get("seed", wparam.get("seed", "")),
            "network": network,
            "sumo_cfg": wparam.get("combined_file", ""),
            "roadnet_file": wparam.get("roadnetFile", ""),
            "flow_file": wparam.get("flowFile", ""),
            "pedestrian_file": wparam.get("pedestrianFile", ""),
            "runtime_config_path": runtime_cfg_path,
        }

    def _append_jsonl(self, source: str, step: int, metric_obj, extra=None):
        metrics = metric_obj.metric_dict() if hasattr(metric_obj, "metric_dict") else {}
        record = {
            "timestamp": datetime.datetime.now().isoformat(),
            "source": source,
            "step": step,
            "mode": "test",
            "backend": "sumo",
            "metrics": metrics,
        }
        record.update(self._scenario_fields())
        if extra:
            record.update(extra)
        with open(self.metric_jsonl_path, "a") as f:
            f.write(json.dumps(record) + "\n")

    # Episode runner ------------------------------------------------------

    def _run_episode(self, env, agents, metric, total_steps: int = 0,
                     train: bool = False, episode: int = 0) -> tuple[float, int]:
        """Run one greedy (test) episode. `train`/`total_steps` are accepted for
        signature compatibility but no policy update happens here."""
        metric.clear()
        obs = env.reset()
        for ag in agents:
            ag.reset()

        # multi_agent: one agent object per intersection (sub_agents=1)
        # single_agent: one agent object controls all intersections (sub_agents=N)
        multi_agent = len(agents) > 1

        cumulative_reward = 0.0
        i = 0
        max_i = self.test_steps
        dones = [False] * env.n_agents
        self._last_episode_obs = obs[0].copy()
        self._last_episode_phase = agents[0].get_phase().copy()
        self._episode_alpha_steps = []

        while i < max_i and not all(dones):
            if i % self.action_interval != 0:
                i += 1
                continue

            if multi_agent:
                phases = [ag.get_phase() for ag in agents]
                actions_list = [
                    ag.get_action(obs[j], phases[j], test=True)
                    for j, ag in enumerate(agents)
                ]
                action = np.concatenate(actions_list)
            else:
                agent = agents[0]
                phase = agent.get_phase()
                action = agent.get_action(obs[0], phase, test=True)

            rewards_accum = []
            for _ in range(self.action_interval):
                obs, rewards, dones, _ = env.step(action)
                if multi_agent:
                    rewards_accum.append(np.array([float(r) for r in rewards]))
                else:
                    rewards_accum.append(rewards[0])
                i += 1
                if all(dones):
                    break

            mean_reward = np.mean(np.asarray(rewards_accum), axis=0)
            cumulative_reward += float(np.asarray(mean_reward).mean())
            metric.update(mean_reward)

            cur_phase = agents[0].get_phase()
            self._last_episode_obs = obs[0].copy()
            self._last_episode_phase = cur_phase.copy()

            if hasattr(agents[0], 'get_gate_alpha'):
                _a = agents[0].get_gate_alpha(obs[0], cur_phase)
                if _a is not None:
                    self._episode_alpha_steps.append(_a)

        return cumulative_reward, total_steps
