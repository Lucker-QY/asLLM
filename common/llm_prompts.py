"""
Prompt templates and response parser for the pseudo-dual-LLM controller.

Two roles use the same local model with different system prompts:
  HERALD role  — predicts future queue state per intersection.
  CONTROLLER role — picks phase + duration given multi-objective state.

SUMO context: phases are numbered 0..P-1 (not named ETWT/NTST like CityFlow).
Multi-objective priorities mirror d2marl weights (queue=HIGH, max_wait=HIGH,
over_limit=MEDIUM, pedestrian=MEDIUM) but expressed as categorical labels.
"""

from __future__ import annotations
import json
import re


# ── System prompts ────────────────────────────────────────────────────────────

HERALD_SYSTEM = (
    "You are a traffic flow predictor for a SUMO-based urban intersection. "
    "Given the current vehicle queue counts, running (non-stopped) vehicle counts, "
    "and max waiting times per intersection, predict the total queue count at this "
    "intersection after approximately 15 seconds of green signal. "
    "Output ONLY a valid JSON object with exactly one key: "
    "\"predicted_queue\" (integer, the estimated total waiting vehicles). "
    "Do not output any prose or explanation."
)

CONTROLLER_SYSTEM = (
    "You are a multi-objective traffic signal controller for a SUMO intersection. "
    "You simultaneously optimize four objectives: "
    "(1) vehicle queue length [priority: HIGH], "
    "(2) vehicle max waiting time [priority: HIGH], "
    "(3) vehicles exceeding the wait threshold [priority: MEDIUM], "
    "(4) pedestrian queue and waiting time [priority: MEDIUM]. "
    "Based on the current state, select the best signal phase (integer index) "
    "and a green duration in seconds. "
    "Respond with EXACTLY ONE LINE in this format: "
    "<signal>PHASE_INDEX</signal><duration>SECONDS</duration> "
    "where PHASE_INDEX is an integer in [0, NUM_PHASES-1] and "
    "SECONDS is an integer in [5, 40]. "
    "Do NOT include any other text."
)


# ── User prompt builders ──────────────────────────────────────────────────────

def build_herald_user_prompt(
    inter_id: str,
    total_queue: int,
    total_running: int,
    max_wait_sec: float,
    current_phase: int,
    num_phases: int,
) -> str:
    return (
        f"Intersection: {inter_id}\n"
        f"Current phase: {current_phase} (of {num_phases} phases)\n"
        f"Current total queue (waiting vehicles): {total_queue}\n"
        f"Current running vehicles: {total_running}\n"
        f"Current max vehicle wait time: {max_wait_sec:.1f}s\n"
        f"Predict the total queue at this intersection after 15 seconds of green. "
        f"Output JSON: {{\"predicted_queue\": <integer>}}"
    )


def build_controller_user_prompt(
    inter_id: str,
    num_phases: int,
    current_phase: int,
    phase_queues: list[int],
    phase_herald_preds: list[int],
    max_wait_sec: float,
    over_limit_count: int,
    soft_limit_sec: float,
    hard_limit_sec: float,
    over_limit_threshold_sec: float,
    ped_queue: float,
    ped_max_wait_sec: float,
    ped_approach: float,
    neighbor_summaries: list[str],
    has_ped: bool = True,
) -> str:
    lines = [
        f"Intersection: {inter_id}",
        f"Current phase: {current_phase}",
        f"Dynamic wait thresholds: soft={soft_limit_sec:.0f}s, hard={hard_limit_sec:.0f}s",
        "",
        "Per-phase state (current queue | herald-predicted queue):",
    ]
    for p in range(num_phases):
        lines.append(
            f"  Phase {p}: queue={phase_queues[p]}, "
            f"herald_pred={phase_herald_preds[p]}"
        )
    lines += [
        "",
        f"Intersection-level metrics:",
        f"  max_wait={max_wait_sec:.1f}s  over_limit={over_limit_count}  "
        f"(over_limit = vehicles waiting beyond {over_limit_threshold_sec:.0f}s)",
    ]
    if has_ped and (ped_queue > 0 or ped_approach > 0):
        lines += [
            "",
            "Pedestrian state:",
            f"  ped_queue={ped_queue:.0f}  ped_max_wait={ped_max_wait_sec:.1f}s  "
            f"ped_approach={ped_approach:.0f}",
        ]
    if neighbor_summaries:
        lines += ["", f"Neighbors ({len(neighbor_summaries)}):"]
        for ns in neighbor_summaries:
            lines.append(f"  {ns}")
    lines += [
        "",
        "Priorities: queue=HIGH, max_wait=HIGH, over_limit=MEDIUM, pedestrian=MEDIUM.",
        "If max_wait is above the hard threshold, prevent starvation by prioritizing "
        "the phase with the largest waiting pressure.",
        "",
        f"Choose phase index (0 to {num_phases - 1}) and duration (5 to 40 seconds).",
        "Output: <signal>PHASE_INDEX</signal><duration>SECONDS</duration>",
    ]
    return "\n".join(lines)


# ── Response parsers ──────────────────────────────────────────────────────────

_PHASE_RE    = re.compile(r'<signal>\s*(\d+)\s*</signal>')
_DUR_RE      = re.compile(r'<duration>\s*(\d+)\s*</duration>')
_HERALD_JSON = re.compile(r'\{[^}]*"predicted_queue"\s*:\s*(\d+)[^}]*\}')


def parse_herald(text: str) -> int | None:
    """Return predicted_queue integer from Herald LLM output, or None."""
    m = _HERALD_JSON.search(text)
    if m:
        return int(m.group(1))
    # Fallback: try bare JSON parse
    try:
        obj = json.loads(text.strip())
        if "predicted_queue" in obj:
            return int(obj["predicted_queue"])
    except Exception:
        pass
    return None


def parse_decision(text: str, num_phases: int,
                   dur_min: int = 5, dur_max: int = 40) -> tuple[int, int] | None:
    """
    Parse Controller LLM output.
    Returns (phase_idx, duration) or None if parsing fails.
    """
    pm = _PHASE_RE.search(text)
    dm = _DUR_RE.search(text)
    if not pm or not dm:
        return None
    phase = int(pm.group(1))
    dur   = int(dm.group(1))
    if not (0 <= phase < num_phases):
        return None
    dur = int(max(dur_min, min(dur_max, dur)))
    return phase, dur
