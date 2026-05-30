"""
LLMControllerAgent — LLM-as-controller for SUMO traffic signal control.

Architecture (pseudo-Dual-LLM):
  Same local vLLM model plays two roles via different system prompts:
    1. Herald role  : predicts future queue state (runs first).
    2. Controller role: picks phase + duration given multi-objective state
                        and Herald prediction (runs second).

  On the first decision step, the algorithmic Herald (common/herald.py)
  substitutes for the LLM Herald to avoid cold-start latency.

  Within each get_action() call, only intersections whose remaining_duration
  has expired issue new LLM calls (batched together). Others return the
  cached phase action unchanged, extending the current green.

No training: remember(), train() are no-ops. Compatible with SumoDirectTrainer
when action_interval=1 (per-second stepping).
"""

from __future__ import annotations

import os
import xml.etree.ElementTree as ET
import numpy as np
from collections import deque

from . import RLAgent
from common.registry import Registry
from agent import utils
from generator import LaneVehicleGenerator, IntersectionPhaseGenerator
from common.herald import predict_phase_queues, herald_heuristic_duration
from common.llm_prompts import (
    HERALD_SYSTEM, CONTROLLER_SYSTEM,
    build_herald_user_prompt, build_controller_user_prompt,
    parse_herald, parse_decision,
)
from common.llm_inference import init_llm, batch_generate


@Registry.register_model('llm_controller')
class LLMControllerAgent(RLAgent):
    """
    LLM-as-controller agent. Controls all N intersections with one object.
    sub_agents = N (same convention as D2MARLAgent).
    """

    no_train = True  # consumed by LLMTestTrainer

    def __init__(self, world, rank: int, shared_agent=None):
        super().__init__(world, world.intersection_ids[rank])
        self.world      = world
        self.rank       = rank
        self.num_agents = len(world.intersections)
        self.sub_agents = self.num_agents

        # ── Config ────────────────────────────────────────────────────────
        cfg  = Registry.mapping['model_mapping']['setting'].param

        self.num_actions = len(
            world.id2intersection[world.intersection_ids[0]].phases)

        # multi-objective thresholds (used in prompt text)
        self.soft_limit      = float(cfg.get('wait_soft_limit',  60.0))
        self.hard_limit      = float(cfg.get('wait_hard_limit',  90.0))
        self.use_dynamic_wait_limits = cfg.get('dynamic_wait_limits', True)
        self.dynamic_wait_window     = max(1, int(cfg.get('dynamic_wait_window', 200)))
        self.dynamic_wait_soft_sigma = float(cfg.get('dynamic_wait_soft_sigma', 1.0))
        self.dynamic_wait_hard_sigma = float(cfg.get('dynamic_wait_hard_sigma', 2.5))
        self.dynamic_wait_min_gap    = float(cfg.get('dynamic_wait_min_gap', 1.0))
        self._mwt_history            = deque(maxlen=self.dynamic_wait_window)
        self._dyn_soft_limit         = float(self.soft_limit)
        self._dyn_hard_limit         = float(self.hard_limit)

        self.ped_soft_limit  = float(cfg.get('ped_soft_limit',  20.0))
        self.ped_hard_limit  = float(cfg.get('ped_hard_limit',  45.0))

        # herald / decision config
        self.duration_min         = int(cfg.get('duration_min', 5))
        self.duration_max         = int(cfg.get('duration_max', 40))
        self.duration_clip_default= int(cfg.get('duration_clip_default', 10))
        self.use_llm_herald       = bool(cfg.get('use_llm_herald', True))
        self.neighbor_K           = int(cfg.get('neighbor_K', self.num_actions))
        self.herald_lookahead_sec = float(cfg.get('herald_lookahead_seconds', 15.0))
        self.over_limit_threshold = float(cfg.get('wait_count_threshold', 60.0))
        self.wait_guard_enabled   = bool(cfg.get('wait_guard_enabled', True))

        # ped flags
        self._has_sumo_world = hasattr(world, 'get_vehicle_stats_per_inter')
        self._has_ped_world  = hasattr(world, 'get_ped_stats_per_inter')
        self.phase_wait_thresholds = self._derive_phase_wait_thresholds()

        # ── Generators (same as d2marl) ───────────────────────────────────
        self.ob_generators    = []
        self.phase_generators = []
        self.queue_generators = []

        for inter_id in world.intersection_ids:
            inter = world.id2intersection[inter_id]
            self.ob_generators.append(
                LaneVehicleGenerator(world, inter, ["lane_count"], average=None))
            self.phase_generators.append(
                IntersectionPhaseGenerator(world, inter, ["phase"],
                                           targets=["cur_phase"], negative=False))
            self.queue_generators.append(
                LaneVehicleGenerator(world, inter, ["lane_waiting_count"],
                                     in_only=True, negative=False))

        self.lane_dim = self.ob_generators[0].ob_length

        # ── Adjacency (K-nearest neighbours) ─────────────────────────────
        self._adj_idx = self._build_adj_indices()   # (N, K)

        # ── Per-intersection cached state ─────────────────────────────────
        self.cached_action      = np.zeros(self.num_agents, dtype=np.int64)
        self.remaining_duration = np.zeros(self.num_agents, dtype=np.int32)
        self.last_herald_pred   = [None] * self.num_agents  # int | None

        # ── Diagnostics ───────────────────────────────────────────────────
        self.parse_failures = 0
        self.llm_calls      = 0
        self.safety_overrides = 0
        self.phase_action_counts = np.zeros(self.num_actions, dtype=np.int64)
        self.duration_sum = 0.0
        self._step_count    = 0

        # ── vLLM init ─────────────────────────────────────────────────────
        if shared_agent is None:
            llm_cfg = cfg.get('llm', {})
            model_path             = llm_cfg.get('model_path',
                '/share/home/u07102/liyuxiang/LLM/gemma-4-31B-it')
            max_model_len          = int(llm_cfg.get('max_model_len', 4096))
            temperature            = float(llm_cfg.get('temperature', 0.1))
            top_p                  = float(llm_cfg.get('top_p', 0.9))
            max_tokens             = int(llm_cfg.get('max_tokens', 512))
            tensor_parallel_size   = int(llm_cfg.get('tensor_parallel_size', 2))
            gpu_memory_utilization = float(llm_cfg.get('gpu_memory_utilization', 0.85))
            dtype                  = llm_cfg.get('dtype', 'bfloat16')
            init_llm(model_path, max_model_len, temperature, top_p, max_tokens,
                     tensor_parallel_size, gpu_memory_utilization, dtype)

    # ── Adjacency ──────────────────────────────────────────────────────────

    def _build_adj_indices(self) -> np.ndarray:
        """Build (N, K) adjacency index array from SUMO road topology."""
        N, K   = self.num_agents, self.neighbor_K
        adj    = np.zeros((N, K), dtype=np.int64)
        id2idx = self.world.id2idx

        for i, inter in enumerate(self.world.intersections):
            neighbors: set = set()
            for road in inter.roads:
                if isinstance(road, str):
                    try:
                        from_j = self.world.eng.edge.getFromJunction(road)
                        to_j   = self.world.eng.edge.getToJunction(road)
                        for node in (from_j, to_j):
                            if node != inter.id and node in id2idx:
                                neighbors.add(id2idx[node])
                    except Exception:
                        pass
                else:
                    for node in (road["startIntersection"], road["endIntersection"]):
                        if node != inter.id and node in id2idx:
                            neighbors.add(id2idx[node])
            neighbors_list = sorted(neighbors)[:K]
            while len(neighbors_list) < K:
                neighbors_list.append(i)
            adj[i] = np.array(neighbors_list[:K], dtype=np.int64)
        return adj

    # ── Observations ───────────────────────────────────────────────────────

    def get_ob(self) -> np.ndarray:
        return np.array([g.generate() for g in self.ob_generators],
                        dtype=np.float32)

    def get_phase(self) -> np.ndarray:
        return np.concatenate(
            [g.generate() for g in self.phase_generators]).astype(np.int8)

    def _get_queue_per_lane(self) -> np.ndarray:
        """(N, lane_dim_in) per-lane waiting counts (in_only)."""
        rows = []
        for g in self.queue_generators:
            raw = g.generate()
            rows.append(np.array(raw, dtype=np.float32).ravel())
        # Pad/trim to uniform width
        lens = [r.shape[0] for r in rows]
        width = max(lens) if lens else 0
        out = np.zeros((self.num_agents, width), dtype=np.float32)
        for i, r in enumerate(rows):
            out[i, :len(r)] = r
        return out

    def _get_total_queue(self) -> np.ndarray:
        """(N,) total waiting vehicles per intersection."""
        q_lanes = self._get_queue_per_lane()
        return q_lanes.sum(axis=1)

    def _get_veh_stats(self):
        if not self._has_sumo_world:
            return {}
        soft, hard = self._current_wait_limits()
        return self.world.get_vehicle_stats_per_inter(
            self.world.intersection_ids,
            soft_limit=soft, hard_limit=hard,
            huber_delta=float(Registry.mapping['model_mapping']['setting']
                              .param.get('huber_delta', 30.0)),
            over_limit_threshold=self.over_limit_threshold,
            penalty_cap=float(Registry.mapping['model_mapping']['setting']
                              .param.get('max_penalty_cap', 2000.0)),
        )

    def _current_wait_limits(self):
        if self.use_dynamic_wait_limits:
            return self._dyn_soft_limit, self._dyn_hard_limit
        return self.soft_limit, self.hard_limit

    def _update_dynamic_wait_limits(self, veh_stats: dict) -> None:
        if not self.use_dynamic_wait_limits:
            return
        lane_norm = veh_stats.get('lane_raw_max_wait')
        if lane_norm is None:
            return
        lane_norm = np.asarray(lane_norm, dtype=np.float32)
        _, hard = self._current_wait_limits()
        raw_max = np.max(lane_norm, axis=1) * max(float(hard), 1e-6)
        raw_max = raw_max[np.isfinite(raw_max)]
        if raw_max.size > 0:
            self._mwt_history.append(float(np.max(raw_max)))

        if len(self._mwt_history) < self.dynamic_wait_window:
            return
        arr   = np.asarray(self._mwt_history, dtype=np.float32)
        mu, sigma = float(np.mean(arr)), float(np.std(arr))
        new_soft = max(0.0, mu + self.dynamic_wait_soft_sigma * sigma)
        new_hard = max(new_soft + self.dynamic_wait_min_gap,
                       mu + self.dynamic_wait_hard_sigma * sigma)
        self._dyn_soft_limit = new_soft
        self._dyn_hard_limit = new_hard

    def _get_ped_arrays(self):
        if self._has_ped_world:
            return self.world.get_ped_stats_per_inter(self.world.intersection_ids)
        zeros = np.zeros(self.num_agents, dtype=np.float32)
        return zeros, zeros

    def _sumo_net_path(self) -> str | None:
        try:
            cfg_path = getattr(self.world, 'sumo_config_path', None)
            sumo_dict = getattr(self.world, 'sumo_dict', None)
            if sumo_dict is None and cfg_path:
                import json
                with open(cfg_path, 'r', encoding='utf-8') as f:
                    sumo_dict = json.load(f)
            if not sumo_dict:
                return None
            base_dir = sumo_dict.get('dir', '')
            roadnet_file = sumo_dict.get('roadnetFile', '')
            if not roadnet_file:
                return None
            return os.path.join(base_dir, roadnet_file)
        except Exception:
            return None

    def _derive_phase_wait_thresholds(self) -> list[list[float]]:
        """
        Estimate each phase's acceptable max wait from the original SUMO fixed
        timing: threshold ~= total nominal green cycle - this phase's green.
        For a standard 4-phase 30s plan, this gives 120-30 = 90s without a
        hand-tuned guard constant.
        """
        fallback = [
            [float(self.hard_limit) for _ in range(self.num_actions)]
            for _ in range(self.num_agents)
        ]
        net_path = self._sumo_net_path()
        if not net_path or not os.path.exists(net_path):
            return fallback

        try:
            root = ET.parse(net_path).getroot()
        except Exception:
            return fallback

        by_id = {}
        all_thresholds = []
        for logic in root.iter('tlLogic'):
            logic_id = logic.attrib.get('id')
            durations = []
            raw_durations = []
            for phase in logic.findall('phase'):
                try:
                    dur = float(phase.attrib.get('duration', 0.0))
                except (TypeError, ValueError):
                    continue
                if dur <= 0:
                    continue
                raw_durations.append(dur)
            if not raw_durations:
                continue
            min_duration = min(raw_durations)
            for phase in logic.findall('phase'):
                state = phase.attrib.get('state', '')
                try:
                    dur = float(phase.attrib.get('duration', 0.0))
                except (TypeError, ValueError):
                    continue
                if dur <= min_duration:
                    continue
                if 'y' in state.lower():
                    continue
                if not any(ch in state for ch in ('G', 'g')):
                    continue
                durations.append(dur)
            if not durations:
                continue
            cycle_green = sum(durations)
            thresholds = [max(1.0, cycle_green - dur) for dur in durations]
            by_id[logic_id] = thresholds
            all_thresholds.extend(thresholds)

        if not all_thresholds:
            return fallback
        global_fallback = float(np.median(np.asarray(all_thresholds, dtype=np.float32)))

        result = []
        for inter_id in self.world.intersection_ids:
            thresholds = list(by_id.get(inter_id, []))
            if len(thresholds) < self.num_actions:
                thresholds.extend([global_fallback] * (self.num_actions - len(thresholds)))
            result.append([float(x) for x in thresholds[:self.num_actions]])
        return result

    # ── Phase-lane index map ───────────────────────────────────────────────

    def _phase_lane_id_list(self, inter_idx: int) -> list[str]:
        gen   = self.queue_generators[inter_idx]

        # Flatten lane IDs from the generator
        if hasattr(gen, 'lanes') and gen.lanes:
            flat = []
            for lane_group in gen.lanes:
                if isinstance(lane_group, (list, tuple)):
                    flat.extend(lane_group)
                else:
                    flat.append(lane_group)
            lane_id_list = flat
        else:
            lane_id_list = []
        return lane_id_list

    def _build_phase_lane_indices(self, inter_idx: int) -> list[list[int]]:
        """
        Map phase p → list of lane indices in queue_generators[inter_idx].
        Intersections use phase_available_startlanes[p] (list of lane IDs).
        We match these against the generator's lane list.
        """
        inter = self.world.intersections[inter_idx]
        lane_id_list = self._phase_lane_id_list(inter_idx)

        lane_id_to_idx = {lid: idx for idx, lid in enumerate(lane_id_list)}

        result = []
        for p in range(self.num_actions):
            available = getattr(inter, 'phase_available_startlanes', [[]])[p] \
                        if p < len(getattr(inter, 'phase_available_startlanes', [])) \
                        else []
            idxs = [lane_id_to_idx[lid]
                    for lid in available if lid in lane_id_to_idx]
            if not idxs:
                # fallback: even partition
                width = max(1, len(lane_id_list) // self.num_actions)
                start = p * width
                idxs  = list(range(start, min(start + width, len(lane_id_list))))
            result.append(idxs if idxs else [0])
        return result

    def _build_phase_lane_ids(self, inter_idx: int) -> list[list[str]]:
        inter = self.world.intersections[inter_idx]
        lane_id_list = self._phase_lane_id_list(inter_idx)

        result = []
        for p in range(self.num_actions):
            available = getattr(inter, 'phase_available_startlanes', [[]])[p] \
                        if p < len(getattr(inter, 'phase_available_startlanes', [])) \
                        else []
            lanes = [lane_id for lane_id in available if lane_id in lane_id_list]
            if not lanes:
                width = max(1, len(lane_id_list) // self.num_actions)
                start = p * width
                lanes = lane_id_list[start:min(start + width, len(lane_id_list))]
            result.append(lanes)
        return result

    def _phase_wait_seconds(self, lane_ids_by_phase):
        waits = []
        lane_stat_fn = getattr(self.world, '_lane_vehicle_stats', None)
        if lane_stat_fn is None:
            return [0.0 for _ in lane_ids_by_phase]

        for lanes in lane_ids_by_phase:
            if not lanes:
                waits.append(0.0)
                continue
            max_wait = 0.0
            for lane_id in lanes:
                try:
                    _, _, lane_wait, _ = lane_stat_fn(
                        lane_id, self.over_limit_threshold)
                except Exception:
                    lane_wait = 0.0
                if lane_wait > max_wait:
                    max_wait = float(lane_wait)
            waits.append(max_wait)
        return waits

    def _safety_guard_decision(
        self, current_phase, phase_queues, phase_herald_preds, phase_waits,
        phase_thresholds,
    ):
        if not self.wait_guard_enabled:
            return None
        if not phase_waits or not phase_thresholds:
            return None
        scores = []
        triggered = False
        for q, hq, wt, threshold in zip(
            phase_queues, phase_herald_preds, phase_waits, phase_thresholds
        ):
            threshold = max(float(threshold), 1.0)
            ratio = float(wt) / threshold
            if ratio >= 1.0:
                triggered = True
            scores.append(ratio * 1000.0 + float(q) + 0.5 * float(hq))
        if not triggered:
            return None
        best_phase = int(np.argmax(scores))
        return best_phase, self.duration_max

    # ── Core decision logic ────────────────────────────────────────────────

    def get_action(self, ob: np.ndarray, phase: np.ndarray,
                   test: bool = False) -> np.ndarray:
        """
        Called every action_interval (set to 1s in config) by the trainer.

        For intersections with remaining_duration > 0: decrement and return cache.
        For expired intersections: gather state, run dual-LLM, update cache.
        Returns (N,) phase action array.
        """
        self._step_count += 1
        self.remaining_duration -= 1

        # Identify which intersections need a new decision
        expired = np.where(self.remaining_duration <= 0)[0]
        if len(expired) == 0:
            return self.cached_action.copy()

        # ── Build per-intersection state ──────────────────────────────────
        ob_arr     = self.get_ob()             # (N, lane_dim)
        q_per_lane = self._get_queue_per_lane()  # (N, in_lane_dim)
        total_q    = q_per_lane.sum(axis=1)    # (N,)
        cur_phase  = self.get_phase()          # (N,)

        veh_stats  = self._get_veh_stats()
        self._update_dynamic_wait_limits(veh_stats)
        soft, hard = self._current_wait_limits()

        max_wait_arr    = np.zeros(self.num_agents, dtype=np.float32)
        over_limit_arr  = np.zeros(self.num_agents, dtype=np.float32)
        raw_mw = np.zeros((self.num_agents, q_per_lane.shape[1]), dtype=np.float32)
        if self._has_sumo_world and veh_stats:
            raw_mw = np.asarray(veh_stats.get('lane_raw_max_wait',
                                              np.zeros((self.num_agents, 1))),
                                dtype=np.float32)
            max_wait_arr = np.max(raw_mw, axis=1) * max(float(hard), 1e-6)
            over_limit_arr = np.asarray(
                veh_stats.get('over_limit_arr',
                              np.zeros(self.num_agents)), dtype=np.float32)

        ped_q, ped_ap = self._get_ped_arrays()
        ped_mw = np.zeros(self.num_agents, dtype=np.float32)
        if self._has_ped_world:
            ped_mw = self.world.get_ped_max_wait_per_inter(
                self.world.intersection_ids)

        # ── Herald step: predict per-phase queue for each expired intersection
        herald_preds_all: list[list[int]] = [None] * self.num_agents

        if self.use_llm_herald and self._step_count > 1:
            # LLM Herald batch for expired intersections
            herald_user_prompts   = []
            herald_system_prompts = []
            for i in expired:
                inter_id = self.world.intersection_ids[i]
                running  = max(0, int(ob_arr[i].sum()) - int(total_q[i]))
                herald_user_prompts.append(build_herald_user_prompt(
                    inter_id    = inter_id,
                    total_queue = int(total_q[i]),
                    total_running = running,
                    max_wait_sec = float(max_wait_arr[i]),
                    current_phase = int(cur_phase[i]),
                    num_phases    = self.num_actions,
                ))
                herald_system_prompts.append(HERALD_SYSTEM)

            self.llm_calls += len(expired)
            herald_raw = batch_generate(herald_user_prompts, herald_system_prompts)

            for k, i in enumerate(expired):
                pred_q = parse_herald(herald_raw[k])
                self.last_herald_pred[i] = pred_q
                if pred_q is None:
                    continue
                pli = self._build_phase_lane_indices(i)
                pq_now = [int(q_per_lane[i][idxs].sum()) for idxs in pli]
                total_now = max(sum(pq_now), 1)
                llm_total = max(int(pred_q), 0)
                herald_preds_all[i] = [
                    int(round(q / total_now * llm_total)) for q in pq_now
                ]
        # Fall through to algorithmic herald for first step or use_llm_herald=False
        for i in expired:
            if herald_preds_all[i] is None:
                # Build phase_lane_indices and compute algorithmic herald
                pli = self._build_phase_lane_indices(i)
                total_lane_q = q_per_lane[i]
                total_lane_c = ob_arr[i] if ob_arr[i].shape[0] == len(total_lane_q) \
                               else np.zeros_like(total_lane_q)
                # Trim/align lengths
                L = min(len(total_lane_c), len(total_lane_q))
                pq = predict_phase_queues(
                    total_lane_c[:L], total_lane_q[:L], pli,
                    duration_sec=self.herald_lookahead_sec)
                herald_preds_all[i] = pq
            else:
                # Convert LLM scalar prediction to per-phase list using
                # current per-phase queue proportionally scaled
                pli = self._build_phase_lane_indices(i)
                pq_now = [int(q_per_lane[i][idxs].sum()) for idxs in pli]
                total_now = max(sum(pq_now), 1)
                llm_total = max(self.last_herald_pred[i] or 0, 0)
                # Distribute LLM prediction proportionally
                herald_preds_all[i] = [
                    int(round(q / total_now * llm_total)) for q in pq_now
                ]

        # ── Controller step: one LLM call per expired intersection ────────
        ctrl_user_prompts   = []
        ctrl_system_prompts = []
        ctrl_contexts       = []

        for i in expired:
            inter_id   = self.world.intersection_ids[i]
            pli        = self._build_phase_lane_indices(i)
            phase_lanes = self._build_phase_lane_ids(i)
            phase_q    = [int(q_per_lane[i][idxs].sum()) for idxs in pli]
            hpred      = herald_preds_all[i] or phase_q
            phase_wait = self._phase_wait_seconds(phase_lanes)
            phase_thresholds = self.phase_wait_thresholds[i]

            # Neighbor summaries (K nearest)
            neighbor_summaries = []
            for nb_idx in self._adj_idx[i]:
                if nb_idx == i:
                    continue
                nb_id    = self.world.intersection_ids[nb_idx]
                nb_q     = int(total_q[nb_idx])
                nb_phase = int(cur_phase[nb_idx])
                neighbor_summaries.append(
                    f"{nb_id}: queue={nb_q}, phase={nb_phase}")

            ctrl_user_prompts.append(build_controller_user_prompt(
                inter_id          = inter_id,
                num_phases        = self.num_actions,
                current_phase     = int(cur_phase[i]),
                phase_queues      = phase_q,
                phase_herald_preds= hpred,
                max_wait_sec      = float(max_wait_arr[i]),
                over_limit_count  = int(over_limit_arr[i]),
                soft_limit_sec    = float(soft),
                hard_limit_sec    = float(hard),
                over_limit_threshold_sec = float(self.over_limit_threshold),
                ped_queue         = float(ped_q[i]),
                ped_max_wait_sec  = float(ped_mw[i]),
                ped_approach      = float(ped_ap[i]),
                neighbor_summaries= neighbor_summaries,
                has_ped           = self._has_ped_world,
            ))
            ctrl_system_prompts.append(CONTROLLER_SYSTEM)
            ctrl_contexts.append((
                int(cur_phase[i]), phase_q, hpred, phase_wait, phase_thresholds))

        self.llm_calls += len(expired)
        ctrl_raw = batch_generate(ctrl_user_prompts, ctrl_system_prompts)

        # ── Parse + fallback ──────────────────────────────────────────────
        for k, i in enumerate(expired):
            result = parse_decision(ctrl_raw[k], self.num_actions,
                                    self.duration_min, self.duration_max)
            if result is not None:
                new_phase, new_dur = result
            else:
                self.parse_failures += 1
                pli   = self._build_phase_lane_indices(i)
                pq    = [int(q_per_lane[i][idxs].sum()) for idxs in pli]
                new_phase = int(np.argmax(pq))
                new_dur   = herald_heuristic_duration(int(total_q[i]))
                new_dur   = int(max(self.duration_min,
                                    min(self.duration_max, new_dur)))

            guard_result = self._safety_guard_decision(*ctrl_contexts[k])
            if guard_result is not None and guard_result != (new_phase, new_dur):
                new_phase, new_dur = guard_result
                self.safety_overrides += 1

            self.cached_action[i]      = new_phase
            self.remaining_duration[i] = new_dur
            self.phase_action_counts[new_phase] += 1
            self.duration_sum += float(new_dur)

        return self.cached_action.copy()

    # ── RL interface stubs (no-ops for test-only mode) ─────────────────────

    def get_reward(self) -> np.ndarray:
        return np.zeros(self.num_agents, dtype=np.float32)

    def remember(self, *args, **kwargs):
        pass

    def train(self, *args, **kwargs) -> float:
        return 0.0

    def update_target_network(self):
        pass

    def sample(self) -> np.ndarray:
        return np.random.randint(0, self.num_actions, self.num_agents)

    def save_model(self, e) -> str:
        return ""

    def save_model_no_print(self, e) -> str:
        return ""

    def load_model(self, *args, **kwargs):
        pass

    # ── Reset ──────────────────────────────────────────────────────────────

    def reset(self):
        self.cached_action[:]      = 0
        self.remaining_duration[:] = 0
        self.last_herald_pred      = [None] * self.num_agents
        self._step_count           = 0
        self.safety_overrides      = 0
        self.phase_action_counts[:] = 0
        self.duration_sum          = 0.0

        for i, inter_id in enumerate(self.world.intersection_ids):
            inter = self.world.id2intersection[inter_id]
            self.ob_generators[i] = LaneVehicleGenerator(
                self.world, inter, ["lane_count"], average=None)
            self.phase_generators[i] = IntersectionPhaseGenerator(
                self.world, inter, ["phase"],
                targets=["cur_phase"], negative=False)
            self.queue_generators[i] = LaneVehicleGenerator(
                self.world, inter, ["lane_waiting_count"],
                in_only=True, negative=False)
