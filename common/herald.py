"""
Algorithmic Herald for SUMO — SUMO-adapted queue prediction.

GLLT's heraldmaker_v2 relies on CityFlow per-vehicle position/speed dicts.
This SUMO version uses lane-level aggregate counts (already available from
d2marl's generators) and a simple kinematic estimate to predict how many
running vehicles will join the queue within a given green-phase duration.

Used as:
  1. Bootstrap on the first decision step (before LLM Herald is available).
  2. Feature for the Herald LLM prompt (what the algorithm predicts).

Reference: GLLT heraldmaker_v2 in models/Llama.py.
"""

from __future__ import annotations
import numpy as np


def predict_lane_queue(
    lane_counts: np.ndarray,
    lane_waiting: np.ndarray,
    duration_sec: float = 15.0,
    lane_length_m: float = 200.0,
    avg_speed_ms: float = 11.0,
) -> np.ndarray:
    """
    Predict per-lane queue after `duration_sec` seconds of green.

    lane_counts  : (L,) total vehicles per lane (running + waiting)
    lane_waiting : (L,) currently waiting vehicles per lane
    Returns      : (L,) predicted queue per lane (integer, clamped ≥ 0)

    Arrival model:
      running = total - waiting
      fraction_arriving = min(1.0, duration / travel_time)
      travel_time        = lane_length / avg_speed
      predicted_queue   = waiting + floor(running * fraction_arriving)
    """
    lane_running = np.maximum(0.0, lane_counts - lane_waiting)
    travel_time = lane_length_m / max(avg_speed_ms, 0.1)
    fraction = min(1.0, duration_sec / travel_time)
    arriving = np.floor(lane_running * fraction)
    return (lane_waiting + arriving).astype(int)


def predict_phase_queues(
    lane_counts: np.ndarray,
    lane_waiting: np.ndarray,
    phase_lane_indices: list[list[int]],
    duration_sec: float = 15.0,
    lane_length_m: float = 200.0,
    avg_speed_ms: float = 11.0,
) -> list[int]:
    """
    Predict per-phase total queue after `duration_sec` of green.

    lane_counts         : (L,) total vehicles per lane
    lane_waiting        : (L,) waiting vehicles per lane
    phase_lane_indices  : list of P lists, each contains lane indices for that phase
    Returns             : list of P predicted queue totals
    """
    predicted_lane = predict_lane_queue(
        lane_counts, lane_waiting, duration_sec, lane_length_m, avg_speed_ms)
    return [int(predicted_lane[idxs].sum()) for idxs in phase_lane_indices]


def herald_heuristic_duration(queue_total: int) -> int:
    """
    Duration formula from GLLT: (queue * 3) - 1, adjusted, clamped to [5, 40].
    Used as fallback when LLM parse fails.
    """
    dur = max(queue_total, 1) * 3 - 1
    if dur >= 20:
        dur -= 3
    elif dur == 14:
        dur -= 2
    return int(np.clip(dur, 5, 40))
