"""Feature generator for the Advanced-CoLight state definition."""

import numpy as np

from generator.base import BaseGenerator
from world import world_cityflow, world_sumo


def _pad(values, length, fill=0.0):
    arr = np.asarray(values, dtype=np.float32).reshape(-1)
    if arr.size >= length:
        return arr[:length]
    out = np.full(length, fill, dtype=np.float32)
    out[:arr.size] = arr
    return out


class AdvancedFeatureGenerator(BaseGenerator):
    """Generate efficient pressure and last-100m running-vehicle features.

    This mirrors LLMTSCS Advanced-CoLight's two non-phase features:
    traffic_movement_pressure_queue_efficient and lane_enter_running_part.
    """

    APPROACH_INDICES = {
        "W": [0, 1, 2],
        "E": [3, 4, 5],
        "N": [6, 7, 8],
        "S": [9, 10, 11],
    }
    TURN_MAPS = ["S", "W", "N", "N", "E", "S", "W", "N", "E", "E", "S", "W"]

    def __init__(self, world, I, obs_length=100.0, lane_dim=12):
        self.world = world
        self.I = I
        self.obs_length = float(obs_length)
        self.lane_dim = int(lane_dim)
        self.entering_lanes = self._lanes(I.in_roads)
        self.exiting_lanes = self._lanes(I.out_roads)
        self.ob_length = self.lane_dim * 2
        self.world.subscribe(["lane_waiting_count", "lane_vehicles"])

    def _lanes(self, roads):
        lanes = []
        if isinstance(self.world, world_sumo.World):
            for road in roads:
                road_lanes = self.I.road_lane_mapping.get(road, [])
                lanes.extend(sorted(road_lanes, key=lambda lane: int(lane.split("_")[-1])))
        elif isinstance(self.world, world_cityflow.World):
            for road in roads:
                from_zero = (road["startIntersection"] == self.I.id) if self.world.RIGHT else (
                    road["endIntersection"] == self.I.id)
                order = range(len(road["lanes"]))[::(1 if from_zero else -1)]
                lanes.extend([f"{road['id']}_{idx}" for idx in order])
        else:
            raise Exception("NOT IMPLEMENTED YET")
        return lanes

    def _lane_length(self, lane):
        if isinstance(self.world, world_cityflow.World):
            return float(self.world.lane_length.get(lane, self.obs_length))
        return float(self.world.eng.lane.getLength(lane))

    @classmethod
    def _pressure_efficient(cls, enterings, exitings):
        entering = _pad(enterings, 12)
        exiting = _pad(exitings, 12)
        outs = {
            approach: float(np.sum(exiting[idxs]))
            for approach, idxs in cls.APPROACH_INDICES.items()
        }
        return np.asarray(
            [entering[idx] - outs[cls.TURN_MAPS[idx]] / 3.0 for idx in range(12)],
            dtype=np.float32,
        )

    def _waiting_counts(self):
        waiting = self.world.get_info("lane_waiting_count")
        entering = [float(waiting.get(lane, 0.0)) for lane in self.entering_lanes]
        exiting = [float(waiting.get(lane, 0.0)) for lane in self.exiting_lanes]
        return entering, exiting

    def _running_part_cityflow(self):
        lane_vehicles = self.world.get_info("lane_vehicles")
        vehicle_distance = self.world.eng.get_vehicle_distance()
        vehicle_speed = self.world.eng.get_vehicle_speed()
        counts = []
        for lane in self.entering_lanes:
            lane_length = self._lane_length(lane)
            threshold = max(0.0, lane_length - self.obs_length)
            count = 0
            for vehicle in lane_vehicles.get(lane, []) or []:
                if (
                    float(vehicle_distance.get(vehicle, 0.0)) >= threshold
                    and float(vehicle_speed.get(vehicle, 0.0)) > 0.1
                ):
                    count += 1
            counts.append(count)
        return counts

    def _running_part_sumo(self):
        counts = []
        for lane in self.entering_lanes:
            lane_obs = getattr(self.I, "full_observation", {}).get(lane, {})
            lane_length = self._lane_length(lane)
            threshold = max(0.0, lane_length - self.obs_length)
            vehicles = lane_obs.get("vehicles", [])
            counts.append(sum(
                1 for vehicle in vehicles
                if float(vehicle.get("position", 0.0)) >= threshold
                and float(vehicle.get("speed", 0.0)) > 0.1
            ))
        return counts

    def _running_part(self):
        if isinstance(self.world, world_cityflow.World):
            return _pad(self._running_part_cityflow(), self.lane_dim)
        if isinstance(self.world, world_sumo.World):
            return _pad(self._running_part_sumo(), self.lane_dim)
        return np.zeros(self.lane_dim, dtype=np.float32)

    def generate(self):
        entering, exiting = self._waiting_counts()
        pressure = self._pressure_efficient(entering, exiting)
        running_part = self._running_part()
        return np.concatenate([pressure, running_part]).astype(np.float32)
