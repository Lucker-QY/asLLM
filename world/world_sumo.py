"""
Part of this code is borrowed from RESCO: https://github.com/Pi-Star-Lab/RESCO
"""

import os
import sys
from collections import OrderedDict
from math import atan2, pi
import xml.etree.cElementTree as ET

# if 'SUMO_HOME' in os.environ:
#     tools = os.path.join(os.environ['SUMO_HOME'], 'tools')
#     sys.path.append(tools)
# else:
#     sys.exit('No SUMO in environment path')
from common.registry import Registry

import json
import re
import copy
import sys
import numpy as np
sys.path.append("/opt/homebrew/Cellar/sumo/1.15.0/share/sumo/tools")


import sumolib
import libsumo
import traci

class Intersection(object):
    '''
    Intersection Class is mainly used for describing crossing information and defining acting methods.
    '''
    def __init__(self, id, world, phases):
        self.id = id
        self.world = world
        self.eng = self.world.eng
        self.lanes = []
        self.roads = []
        self.outs = []
        self.directions = []
        self.out_roads = []
        self.in_roads = []
        self.road_lane_mapping = {}
        self.interface_flag = world.interface_flag

        # map_name = Registry.mapping['world_mapping']['setting'].param['network']
        # self.lane_order_cf = None
        # self.lane_order_sumo = None
        # if 'signal_config' in Registry.mapping['world_mapping']['setting'].param.keys():
        #     if 'N' in Registry.mapping['world_mapping']['setting'].param['signal_config'][map_name]['cf_order'].keys():
        #         self.lane_order_cf = Registry.mapping['world_mapping']['setting'].param['signal_config'][map_name]['cf_order']
        #         self.lane_order_sumo = Registry.mapping['world_mapping']['setting'].param['signal_config'][map_name]['sumo_order']
        #     else:
        #         if self.id in Registry.mapping['world_mapping']['setting'].param['signal_config'][map_name]['cf_order'].keys():
        #             self.lane_order_cf = Registry.mapping['world_mapping']['setting'].param['signal_config'][map_name]['cf_order'][self.id]
        #             self.lane_order_sumo = Registry.mapping['world_mapping']['setting'].param['signal_config'][map_name]['sumo_order'][self.id]
        #         else:
        #             self.lane_order_cf = Registry.mapping['world_mapping']['setting'].param['signal_config'][map_name]['cf_order'][self.id[3:]] # exclude 'GS_'
        #             self.lane_order_sumo = Registry.mapping['world_mapping']['setting'].param['signal_config'][map_name]['sumo_order'][self.id[3:]]

        # links and phase information of each intersection
        self.current_phase = 0
        self.virtual_phase = 0  # see yellow phase as the same phase after changing
        self.next_phase = 0
        self.current_phase_time = 0

        self.yellow_phase_time = min([i.duration for i in self.eng.trafficlight.getAllProgramLogics(self.id)[0].phases])
        self.map_name = world.map  # TODO: try to add it to Registry later



        self.lane_links = world.eng.trafficlight.getControlledLinks(self.id)
        for link in self.lane_links:
            link = link[0]
            # Skip pedestrian crossing links — their edge IDs contain 'crossing' or
            # 'pedestrian'.  Including them would inflate ob_length (relative to the
            # CityFlow scenario that has no ped crossings) and break sim↔real
            # observation-space alignment.
            if self._is_pedestrian_edge(link[0]):
                continue
            if link[0][:-2] not in self.road_lane_mapping.keys():
                self.road_lane_mapping.update({link[0][:-2]: []})  # assume less than 9 lanes in each road
                self.road_lane_mapping[link[0][:-2]].append(link[0])
                self.roads.append(link[0][:-2])
                self.outs.append(False)
                road = self.eng.lane.getShape(link[0])
                self.directions.append(self._get_direction(road, False))
            elif link[0][:-2] in self.road_lane_mapping.keys() and link[0] not in self.road_lane_mapping[link[0][:-2]]:
                self.road_lane_mapping[link[0][:-2]].append(link[0])
            if link[1][:-2] not in self.road_lane_mapping.keys():
                self.road_lane_mapping.update({link[1][:-2]: []})  # assume less than 9 lanes in each road
                self.road_lane_mapping[link[1][:-2]].append(link[1])
                self.roads.append(link[1][:-2])
                self.outs.append(True)
                road = self.eng.lane.getShape(link[1])
                self.directions.append(self._get_direction(road, True))
            elif link[1][:-2] in self.road_lane_mapping.keys() and link[1] not in self.road_lane_mapping[link[1][:-2]]:
                self.road_lane_mapping[link[1][:-2]].append(link[1])

        self._sort_roads()
        for key in self.road_lane_mapping.keys():
            for lane in self.road_lane_mapping[key]:
                self.lanes.append(lane)

        self.green_phases = phases
        self.phases = [i for i in range(len(phases))]
        self.phase_available_startlanes = []
        self.startlanes = []
        self.phase_available_lanelinks = []
        for r, p in enumerate(self.green_phases):
            tmp_lanelinks = []
            tmp_startane = []
            for n, i in enumerate(p.state):
                if i == 'G' or i == 's':
                    links = self.world.eng.trafficlight.getControlledLinks(self.id)[n][0]
                    tmp_lanelinks.append([links[0], links[1]])
                    if links[0] not in tmp_startane:
                        tmp_startane.append(links[0])
                    if links[0] not in self.startlanes:
                        self.startlanes.append(links[0])
            self.phase_available_startlanes.append(tmp_startane)
            self.phase_available_lanelinks.append(tmp_lanelinks)

        self.full_phases, self.yellow_dict = self.create_yellows(self.green_phases, self.yellow_phase_time, self.interface_flag)
        programs = self.eng.trafficlight.getAllProgramLogics(self.id)
        logic = programs[0]
        logic.type = 0
        logic.phases = self.full_phases
        self.eng.trafficlight.setProgramLogic(self.id, logic)

        # dictionary of remembered features
        self.waiting_times = dict()
        self.full_observation = None
        self.last_step_vehicles = None

        # TODO: check .signals .full_observation .last_stet_vehicles need to be set or not

    def get_adjacent_intersections(self):
        """
        Returns the number of intersections directly connected to this intersection.
        """
        adjacent_intersections = set()
        
        for roadlink in self.roadlinks:
            start, end = roadlink
            if start != self.id:
                adjacent_intersections.add(start)
            if end != self.id:
                adjacent_intersections.add(end)

        self.adjacent_intersections = adjacent_intersections

        print(f"adjacent_intersections: {self.adjacent_intersections}")

    # -----------------------------------------------------------------------
    # Helpers
    # -----------------------------------------------------------------------
    _VEH_CLASSES = frozenset([
        'passenger', 'truck', 'bus', 'motorcycle', 'taxi',
        'emergency', 'coach', 'delivery', 'moped',
    ])
    # SUMO auto-generates internal crossing edges as ':nodeId_cN' and
    # walkingarea edges as ':nodeId_wN'.  These never contain 'crossing' or
    # 'pedestrian' in the string, so a keyword check alone misses them.
    _CROSSING_EDGE_RE = re.compile(r'^:.*_c\d+$')
    _WALKINGAREA_EDGE_RE = re.compile(r'^:.*_w\d+$')

    def _is_pedestrian_edge(self, lane_id: str) -> bool:
        """Return True when lane_id belongs to a pedestrian crossing or sidewalk.

        Three checks, any is sufficient:
          1. 'crossing' or 'pedestrian' appears in the edge portion of the lane ID.
          2. Edge ID matches SUMO's auto-generated crossing (':nodeId_cN') or
             walkingarea (':nodeId_wN') naming convention.
          3. traci/libsumo reports that no motor-vehicle class is allowed on the lane.
        """
        # Strip lane index (_N suffix) to get edge ID
        edge_id = lane_id[:lane_id.rfind('_')] if '_' in lane_id else lane_id
        if 'crossing' in edge_id.lower() or 'pedestrian' in edge_id.lower():
            return True
        if self._CROSSING_EDGE_RE.match(edge_id) or self._WALKINGAREA_EDGE_RE.match(edge_id):
            return True
        try:
            allowed = self.eng.lane.getAllowed(lane_id)
            # allowed == [] means default (all vehicle classes) → NOT pedestrian-only
            if allowed and not (set(allowed) & self._VEH_CLASSES):
                return True
        except Exception:
            pass
        return False

    def _sort_roads(self):
        '''
        _sort_roads
        Sort roads information by arranging an order.

        :param: None
        :return: None
        '''
        order = sorted(range(len(self.roads)),
                       key=lambda i: (self.directions[i],
                                      self.outs[i] if self.world.RIGHT else not self.outs[i]))
        self.roads = [self.roads[i] for i in order]
        self.directions = [self.directions[i] for i in order]
        self.outs = [self.outs[i] for i in order]
        self.out_roads = [self.roads[i] for i, x in enumerate(self.outs) if x]
        self.in_roads = [self.roads[i] for i, x in enumerate(self.outs) if not x]  # TODO: check if its 4

    def reset(self):
        '''
        reset
        Reset information, including current_phase, full_observation and last_step_vehicles, etc.
        
        :param: None
        :return: None
        '''
        self.current_phase_time = 0
        self.virtual_phase = 0
        self.next_phase = 0
        self.waiting_times = dict()
        self.full_observation = None
        self.last_step_vehicles = None
        self.current_phase = self.get_current_phase()
        # eng is set in world
        programs = self.eng.trafficlight.getAllProgramLogics(self.id)
        logic = programs[0]
        logic.type = 0
        logic.phases = self.full_phases
        self.eng.trafficlight.setProgramLogic(self.id, logic)

    def get_current_phase(self):
        '''
        get_current_phase
        Get current phase of current intersection.
        
        :param: None
        :return cur_phase: current phase of current intersection
        '''
        cur_phase = self.eng.trafficlight.getPhase(self.id)
        return cur_phase

    # TODO: change cityflow phase generator into phase property
    def prep_phase(self, new_phase):
        '''
        prep_phase
        Prepare change phase of current intersection

        :param new_phase: phase that will be executed in the later
        :return: None
        '''
        if self.get_current_phase() == new_phase:
            self.next_phase = self.get_current_phase()
            if self.interface_flag:
                self.eng.trafficlight.setPhase(self.id, int(self.next_phase))
            else:
                self.eng.trafficlight.setPhase(self.id, self.next_phase)
            self.current_phase = self.get_current_phase()
        else:
            self.next_phase = new_phase
            # find yellow phase between cur and next phases
            y_key = str(self.get_current_phase()) + '_' + str(new_phase)
            if y_key in self.yellow_dict:
                y_id = self.yellow_dict[y_key]
                if self.interface_flag:
                    self.eng.trafficlight.setPhase(self.id, int(y_id))  # phase turns into yellow here
                else:
                    self.eng.trafficlight.setPhase(self.id, y_id)  # phase turns into yellow here
                self.current_phase = self.get_current_phase()

    def _change_phase(self, phase):
        '''
        _change_phase
        Change phase at current intersection.
        
        :param phase: phase to be executed at the next step
        :return: None
        '''
        if self.interface_flag:
            self.eng.trafficlight.setPhase(self.id, int(phase))
        else:
            self.eng.trafficlight.setPhase(self.id, phase)
        self.current_phase = self.get_current_phase()

    def pseudo_step(self, action):
        '''
        pseudo_step
        Take relative actions and calculate time duration of current phase.
        
        :param action: the changes to take
        :return: None
        '''
        # TODO: check if change state, yellow phase must less than minimum of action time
        # test yellow finished first
        self.virtual_phase = action
        if self.current_phase_time == self.yellow_phase_time:
            self._change_phase(action)
        else:
            if action != self.get_current_phase() and self.current_phase_time > self.yellow_phase_time:
                self.current_phase_time = 0
            if self.current_phase_time == 0:
                self.prep_phase(action)
            elif self.current_phase_time < self.yellow_phase_time:
                self._change_phase(self.current_phase)
            else:
                self._change_phase(action)

        self.current_phase_time += 1

    def observe(self, step_length, distance):
        '''
        observe
        Get observation of the whole roadnet, including lane_waiting_time_count, lane_waiting_count, lane_count and queue_length.
        
        :param step_length: time duration of step
        :param distance: distance limitation that it can only get vehicles which are within the length of the road
        :return: None
        '''
        full_observation = dict()
        all_vehicles = set()
        for lane in self.lanes:
            vehicles = []
            lane_measures = {'lane_waiting_time_count': 0, 'lane_waiting_count': 0, 'lane_count': 0, 'queue_length': 0}
            lane_vehicles = self._get_vehicles(lane, distance)
            for v in lane_vehicles:
                all_vehicles.add(v)
                if v in self.waiting_times:
                    self.waiting_times[v] += step_length
                elif self.eng.vehicle.getWaitingTime(v) > 0:
                    self.waiting_times[v] = self.eng.vehicle.getWaitingTime(v)
                v_measures = dict()
                v_measures['name'] = v
                v_measures['wait'] = self.waiting_times[v] if v in self.waiting_times else 0
                #TODO: CHEC ITS RIGHT CALCULATION?
                lane_measures['queue_length'] = lane_measures['queue_length'] + 1
                v_measures['speed'] = self.eng.vehicle.getSpeed(v)
                v_measures['position'] = self.eng.vehicle.getLanePosition(v)
                vehicles.append(v_measures)
                if v_measures['wait'] > 0:
                    lane_measures['lane_waiting_time_count'] += v_measures['wait']
                    lane_measures['lane_waiting_count'] += 1
                lane_measures['lane_count'] += 1
            lane_measures['vehicles'] = vehicles
            full_observation[lane] = lane_measures
        """
        full_observation['num_vehicles'] = all_vehicles
        if self.last_step_vehicles is None:
            full_observation['arrivals'] = full_observation['num_vehicles']
            full_observation['departures'] = set()
        else:
            full_observation['arrivals'] = self.last_step_vehicles.difference(all_vehicles)
            departs = all_vehicles.difference(self.last_step_vehicles)
            full_observation['departures'] = departs
            # Clear departures from waiting times
            for vehicle in departs:
                if vehicle in self.waiting_times: self.waiting_times.pop(vehicle)
        self.last_step_vehicles = all_vehicles
        """
        self.full_observation = full_observation

    def _get_vehicles(self, lane, max_distance):
        '''
        _get_vehicles
        Get number of vehicles running on the specific lane within max distance.
        
        :param lane: lane id
        :param max_distance: distance limitation that it can only get vehicles which are within the length of the lane
        :return detectable: number of vehicles
        '''
        # TODO: reduce complexity -> find all vehicles within max_distance and on this lane
        detectable = []
        for v in self.eng.lane.getLastStepVehicleIDs(lane):
            path = self.eng.vehicle.getNextTLS(v)
            if len(path) > 0:
                next_light = path[0]
                distance = next_light[2]
                if distance <= max_distance:
                    detectable.append(v)
        return detectable

    # TODO: revert x and y
    def _get_direction(self, road, out=True):
        if out:
            x = road[1][0] - road[0][0]
            y = road[1][1] - road[0][1]
        else:
            x = road[-2][0] - road[-1][0]
            y = road[-2][1] - road[-1][1]
        tmp = atan2(x, y)
        return tmp if tmp >= 0 else (tmp + 2 * pi)

    def create_yellows(self, phases, yellow_length, interface_flag):
        # interface_flag: 1:libsumo, 0: traci
        new_phases = copy.copy(phases)
        yellow_dict = {}    # current phase + next phase keyed to corresponding yellow phase index
        # Automatically create yellow phases, traci will report missing phases as it assumes execution by index order
        for i in range(0, len(phases)):
            for j in range(0, len(phases)):
                if i != j:
                    need_yellow, yellow_str = False, ''
                    for sig_idx in range(len(phases[i].state)):
                        if (phases[i].state[sig_idx] == 'G' or phases[i].state[sig_idx] == 'g') and (phases[j].state[sig_idx] == 'r' or phases[j].state[sig_idx] == 's'):
                            need_yellow = True
                            yellow_str += 'r'
                        else:
                            yellow_str += phases[i].state[sig_idx]
                    if need_yellow:  # If a yellow is required
                        if interface_flag:
                            new_phases.append(libsumo.trafficlight.Phase(yellow_length, yellow_str))
                        else:
                            new_phases.append(traci.trafficlight.Phase(yellow_length, yellow_str))
                        yellow_dict[str(i) + '_' + str(j)] = len(new_phases) - 1  # The index of the yellow phase in SUMO
        return new_phases, yellow_dict




@Registry.register_world('sumo')
class World(object):
    '''
    World Class is mainly used for creating a SUMO engine and maintain information about SUMO world.
    '''
    def __init__(self, sumo_config, placeholder=0, **kwargs):
        if kwargs['interface'] == 'libsumo':
            self.interface_flag = True
        elif kwargs['interface'] == 'traci':
            self.interface_flag = False
        else:
            raise Exception('NOT IMPORTED YET')
        self.sumo_config_path = sumo_config
        with open(sumo_config) as f:
            sumo_dict = json.load(f)
        self.sumo_dict = sumo_dict
        self.sumo_dir = sumo_dict['dir']
        if sumo_dict['gui'] == True:
            sumo_cmd = [sumolib.checkBinary('sumo-gui'), '--quit-on-end']
        else:
            sumo_cmd = [sumolib.checkBinary('sumo')]
        if not sumo_dict.get('combined_file'):
            sumo_cmd += ['-n', os.path.join(sumo_dict['dir'], sumo_dict['roadnetFile']),
                         '-r', os.path.join(sumo_dict['dir'], sumo_dict['flowFile']),
                         '--no-warnings', str(sumo_dict['no_warning'])] #'--full-output', '/test/out.xml'
        else:
            sumo_cmd += ['-c', os.path.join(sumo_dict['dir'], sumo_dict['combined_file']),
                         '--no-warnings', str(sumo_dict['no_warning'])]

        # Forward the configured seed to SUMO so departure/route randomness
        # is actually controlled, not just logged.
        seed_val = sumo_dict.get('seed')
        if seed_val is not None and seed_val != "":
            sumo_cmd += ['--seed', str(int(seed_val))]


        self.net = os.path.join(sumo_dict['dir'], sumo_dict['roadnetFile'])
        self.route = os.path.join(sumo_dict['dir'], sumo_dict['flowFile'])
        self.sumo_cmd = sumo_cmd
        self.warning = sumo_dict['no_warning']
        print("building world...")
        self.connection_name = sumo_dict['name']
        self.map = sumo_dict['roadnetFile'].split('/')[-1].split('.')[0]
        
        if self.interface_flag:
            libsumo.start(sumo_cmd)
            self.eng = libsumo
        else:
            if not sumo_dict['name']:
                traci.start(sumo_cmd)
                self.eng = traci
            else:
                traci.start(sumo_cmd, label=sumo_dict['name'])
                self.eng = traci.getConnection(sumo_dict['name'])
        # TODO: roadnet not implemented but not necessary
        self.RIGHT = True  # TODO: currently set to be true
        self.interval = sumo_dict['interval']
        self.step_ratio = 1  # TODO: register in Registry later
        self.step_length = 1  # should be 1 in our setting
        self.max_distance = 1000 # TODO: set in registry
        # get all intersections (dict here)
        self.intersection_ids = self.eng.trafficlight.getIDList()
        # prepare phase information for each intersections
        self.green_phases = self.generate_valid_phase()

        # creating all intersections
        self.id2intersection = dict()
        self.intersections = []
        for ts in self.eng.trafficlight.getIDList():
            self.id2intersection[ts] = Intersection(ts, self, self.green_phases[ts])  # this IntSec has different phases
            self.intersections.append(self.id2intersection[ts])
        self.id2idx = {i: idx for idx,i in enumerate(self.id2intersection)}
        # TODO: to see if its necessary to test .intersections or .observe here
        # TODO: to see if pass observation and its shape by generator
        self.all_roads = [x for x in self.eng.edge.getIDList()]
        self.all_lanes = [ x for x in self.eng.lane.getIDList()]
        # for itsec in self.intersections:
        #     for road in itsec.road_lane_mapping.keys():
        #         if itsec.road_lane_mapping[road] and road not in self.all_roads:
        #             # append road name into all_roads if road exists
        #             self.all_roads.append(road)
                    # for lane in itsec.road_lane_mapping[road]:
                    #     if lane not in self.all_lanes:
                    #         self.all_lanes.append(lane)

        # restart eng
        self.run = 0
        self.inside_vehicles = dict()
        self.vehicles = dict()
        for intsec in self.intersections:
            intsec.observe(self.step_length, self.max_distance)
        if self.interface_flag:
            if not self.connection_name:
                libsumo.switch(self.connection_name)
            libsumo.close()
        else:
            if not self.connection_name:
                traci.switch(self.connection_name)
            traci.close()
        self.connection_name = self.map + '-' + self.connection_name
        if not os.path.exists(os.path.join(Registry.mapping['logger_mapping']['path'].path,
                                           self.connection_name)):
            os.mkdir(os.path.join(Registry.mapping['logger_mapping']['path'].path, self.connection_name))

        print('Connection ID', self.connection_name)

        self.info_functions = {
            "vehicles": self.get_vehicles,
            "lane_count": self.get_lane_vehicle_count,
            "lane_waiting_count": self.get_lane_waiting_vehicle_count,
            "lane_vehicles": self.get_lane_vehicles,
            "time": self.get_current_time,
            "vehicle_distance": None,
            "pressure": self.get_pressure,
            "lane_waiting_time_count": self.get_lane_waiting_time_count,
            "lane_delay": self.get_lane_delay,
            "real_delay": self.get_real_delay,
            "vehicle_trajectory": self.get_vehicle_trajectory,
            "history_vehicles": None,
            "phase": self.get_cur_phase,
            "throughput": self.get_cur_throughput,
            "average_travel_time": self.get_average_travel_time,  # was None; now wired
            "segmented_lane_count": self.get_segmented_lane_count,
        }
        self.fns = []
        self.info = {}
        self.vehicle_waiting_time = {}
        self.vehicle_cumulative_waiting_time = {}
        self.vehicle_max_single_wait = {}
        self.history_vehicles = set()
        self._waiting_last_update_ts = None
        self.ped_queue = {}
        self.ped_cumulative_wait = {}
        self.ped_queue_sum = {}
        self.ped_queue_samples = {}
        self.ped_wait_sum = {}        # completed-wait total seconds per lane
        self.ped_wait_count = {}      # completed-wait event count per lane
        self.ped_wait_max = {}
        self._pedestrian_lane_ids = set()
        self._pedestrian_last_update_ts = None
        self._ped_prev_wait = {}      # pid -> last-step getWaitingTime value
        self._ped_lane_of = {}        # pid -> lane when wait started
        self._crossing_lane_to_inter = {}  # crossing lane_id -> intersection_id
        self._crossing_edge_ids = set()    # edge IDs of crossings (for approach detection)
        self.ped_approach = {}             # crossing lane_id -> approaching count
        self.vehicle_trajectory = {}
        self.vehicle_maxspeed = {}
        self.real_delay = {}
        self.vehicle_blocked = {}  # was (); step() calls .update() so must be dict

    def get_adjacent_intersections(self):
        """
        Returns the number of intersections directly connected to this intersection.
        """
        adjacent_intersections = set()
        
        for roadlink in self.roadlinks:
            start, end = roadlink
            if start != self.id:
                adjacent_intersections.add(start)
            if end != self.id:
                adjacent_intersections.add(end)

        self.adjacent_intersections = adjacent_intersections

        print(f"adjacent_intersections: {self.adjacent_intersections}")

    def generate_valid_phase(self):
        '''
        generate_valid_phase
        Generate valid phases that will be executed by intersections later.
        
        :param: None
        :return valid_phases: valid phases that will be executed by intersections later.
        '''
        # Pre-compute vehicle link indices per TLS so we can filter out
        # pedestrian-only phases (where only crossing signal slots have 'G'/'g').
        _veh_classes = Intersection._VEH_CLASSES  # class-level constant
        _crossing_re = Intersection._CROSSING_EDGE_RE
        _walkingarea_re = Intersection._WALKINGAREA_EDGE_RE
        veh_link_indices: dict = {}
        for ts in self.intersection_ids:
            try:
                ctrl_links = self.eng.trafficlight.getControlledLinks(ts)
                veh_idx = set()
                for idx, link_group in enumerate(ctrl_links):
                    if not link_group:
                        continue
                    from_lane = link_group[0][0]
                    edge_id = (from_lane[:from_lane.rfind('_')]
                               if '_' in from_lane else from_lane)
                    if 'crossing' in edge_id.lower() or 'pedestrian' in edge_id.lower():
                        continue
                    # SUMO auto-generates crossing edges as ':nodeId_cN' and
                    # walkingarea as ':nodeId_wN' — neither contains the keywords above.
                    if _crossing_re.match(edge_id) or _walkingarea_re.match(edge_id):
                        continue
                    try:
                        allowed = self.eng.lane.getAllowed(from_lane)
                        if allowed and not (set(allowed) & _veh_classes):
                            continue  # ped-only allowed class
                    except Exception:
                        pass
                    veh_idx.add(idx)
                veh_link_indices[ts] = veh_idx
            except Exception as _e:
                print(f"[PHASE-WARN] getControlledLinks failed for TLS {ts}: {_e}")
                veh_link_indices[ts] = set()  # fallback: can't determine

        valid_phases = dict()
        for i in range(0, 500):    # TODO grab info. directly from tllogic python interface
            for lightID in self.intersection_ids:
                current_phase = self.eng.trafficlight.getRedYellowGreenState(lightID)
                if not lightID in valid_phases:
                    valid_phases[lightID] = []
                has_phase = False
                for phase in valid_phases[lightID]:
                    if phase == current_phase:
                        has_phase = True
                if not has_phase:
                    valid_phases[lightID].append(current_phase)
            self.step_sim()
        for ts in valid_phases:
            veh_idx = veh_link_indices.get(ts, set())
            green_phases = []
            for phase in valid_phases[ts]:     # Convert to SUMO phase type
                if 'y' not in phase:
                    if phase.count('r') + phase.count('s') != len(phase):
                        # Skip pedestrian-only green phases — they have 'G'/'g'
                        # exclusively in crossing signal slots, never in vehicle slots.
                        if veh_idx:
                            has_veh_green = any(
                                idx < len(phase) and phase[idx] in ('G', 'g')
                                for idx in veh_idx
                            )
                            if not has_veh_green:
                                continue  # ped-only phase, skip
                        green_phases.append(self.eng.trafficlight.Phase(self.step_length, phase))
            valid_phases[ts] = green_phases
        return valid_phases

    def step_sim(self):
        '''
        step_sim
        Simulate 1s. The monaco scenario expects .25s steps instead of 1s, account for that here.
        
        :param: None
        :return: None
        '''
        # 
        for _ in range(self.step_ratio):
            self.eng.simulationStep()

    def _update_vehicle_waiting_profile(self):
        ts = self.get_current_time()
        if self._waiting_last_update_ts == ts:
            return

        vehicles = set(self.eng.vehicle.getIDList())
        for vehicle in vehicles:
            self.history_vehicles.add(vehicle)
            prev_wait = float(self.vehicle_waiting_time.get(vehicle, 0.0))
            cur_wait = float(self.eng.vehicle.getWaitingTime(vehicle))
            self.vehicle_waiting_time[vehicle] = cur_wait
            delta = cur_wait - prev_wait
            if delta < 0:
                delta = cur_wait
            if delta > 0:
                self.vehicle_cumulative_waiting_time[vehicle] = \
                    float(self.vehicle_cumulative_waiting_time.get(vehicle, 0.0)) + delta
            else:
                self.vehicle_cumulative_waiting_time.setdefault(vehicle, 0.0)
            self.vehicle_max_single_wait[vehicle] = max(
                float(self.vehicle_max_single_wait.get(vehicle, 0.0)),
                cur_wait,
            )

        for vehicle in list(self.vehicle_waiting_time.keys()):
            if vehicle not in vehicles:
                self.vehicle_waiting_time[vehicle] = 0.0

        self._waiting_last_update_ts = ts

    def get_vehicle_waiting_profile(self):
        self._update_vehicle_waiting_profile()
        return {
            'current': dict(self.vehicle_waiting_time),
            'cumulative': dict(self.vehicle_cumulative_waiting_time),
            'max_single': dict(self.vehicle_max_single_wait),
            'history_vehicles': set(self.history_vehicles),
        }

    def _update_pedestrian_profile(self):
        """Collect per-crossing pedestrian queue length and cumulative wait."""
        ped_queue = {}
        ped_cumulative_wait = {}
        ts = None
        # _is_pedestrian_edge lives on Intersection; borrow it from the first one.
        _is_ped = self.intersections[0]._is_pedestrian_edge
        try:
            ts = float(self.eng.simulation.getTime())

            # Populate _pedestrian_lane_ids and crossing map once per run
            if not self._pedestrian_lane_ids:
                for lane_id in self.eng.lane.getIDList():
                    if _is_ped(lane_id):
                        self._pedestrian_lane_ids.add(lane_id)
                self._crossing_edge_ids = {
                    lid[:lid.rfind('_')] for lid in self._pedestrian_lane_ids
                    if Intersection._CROSSING_EDGE_RE.match(lid[:lid.rfind('_')])
                }
                self._build_crossing_to_inter_map()

            # libsumo does not implement lane.getLastStepPersonIDs; iterate
            # over all active persons and bucket them by current lane instead.
            # Use delta tracking (same as _update_vehicle_waiting_profile) to
            # avoid triangle-sum overcounting: getWaitingTime grows while a
            # person is stopped, so we must add only the increment each step.
            all_persons = list(self.eng.person.getIDList())
            for pid in all_persons:
                try:
                    plid = self.eng.person.getLaneID(pid)
                except Exception:
                    continue
                cur_wait = float(self.eng.person.getWaitingTime(pid))
                prev_wait = float(self._ped_prev_wait.get(pid, 0.0))
                self._ped_prev_wait[pid] = cur_wait

                if cur_wait > 0.0:
                    # Person is currently waiting — only count on pedestrian lanes
                    if plid in self._pedestrian_lane_ids:
                        ped_queue[plid] = ped_queue.get(plid, 0) + 1
                        ped_cumulative_wait[plid] = ped_cumulative_wait.get(plid, 0.0) + 1.0
                        self._ped_lane_of[pid] = plid  # remember lane for when wait ends

                elif prev_wait > 0.0:
                    # Person just started moving — record completed wait event
                    lane_of = self._ped_lane_of.pop(pid, None)
                    if lane_of is not None:
                        self.ped_wait_sum[lane_of] = (
                            float(self.ped_wait_sum.get(lane_of, 0.0)) + prev_wait
                        )
                        self.ped_wait_count[lane_of] = (
                            int(self.ped_wait_count.get(lane_of, 0)) + 1
                        )
                        self.ped_wait_max[lane_of] = max(
                            float(self.ped_wait_max.get(lane_of, 0.0)), prev_wait
                        )

            # Persons who left the simulation without completing — flush as completed
            active = set(all_persons)
            for pid in list(self._ped_prev_wait.keys()):
                if pid not in active:
                    prev_wait = self._ped_prev_wait.pop(pid)
                    lane_of = self._ped_lane_of.pop(pid, None)
                    if lane_of is not None and prev_wait > 0.0:
                        self.ped_wait_sum[lane_of] = (
                            float(self.ped_wait_sum.get(lane_of, 0.0)) + prev_wait
                        )
                        self.ped_wait_count[lane_of] = (
                            int(self.ped_wait_count.get(lane_of, 0)) + 1
                        )

            # Diagnostic: print once per world instance so we can verify ped lanes load
            if not getattr(self, '_ped_diag_printed', False):
                wait_positive = sum(
                    1 for pid in all_persons
                    if float(self.eng.person.getWaitingTime(pid)) > 0
                )
                print(
                    f"[PED-DIAG] ts={ts:.1f} "
                    f"ped_lanes_detected={len(self._pedestrian_lane_ids)} "
                    f"persons_in_sim={len(all_persons)} "
                    f"persons_waiting>0={wait_positive} "
                    f"ped_queue_lanes={len(ped_queue)}"
                )
                self._ped_diag_printed = True

            # Approaching pedestrians: walking (speed > 0), not yet on a crossing,
            # whose next edge IS a crossing — the agent should preemptively go green.
            ped_approach: dict = {}
            if self._crossing_edge_ids:
                for pid in all_persons:
                    try:
                        if self.eng.person.getSpeed(pid) < 0.5:
                            continue
                        cur_edge = self.eng.person.getRoadID(pid)
                        if cur_edge in self._crossing_edge_ids:
                            continue  # already on crossing, counted in ped_queue
                        next_edge = self.eng.person.getNextEdge(pid)
                        if next_edge and next_edge in self._crossing_edge_ids:
                            target_lane = next_edge + '_0'
                            ped_approach[target_lane] = ped_approach.get(target_lane, 0) + 1
                    except Exception:
                        pass

        except Exception as e:
            import traceback
            if getattr(self, '_ped_err_count', 0) < 5:
                print(
                    f"[PED-ERROR] _update_pedestrian_profile failed at ts={ts}: "
                    f"{type(e).__name__}: {e}"
                )
                traceback.print_exc()
                self._ped_err_count = getattr(self, '_ped_err_count', 0) + 1
            ped_queue = {}
            ped_cumulative_wait = {}
            ped_approach = {}

        self.ped_queue = ped_queue
        self.ped_cumulative_wait = ped_cumulative_wait
        self.ped_approach = ped_approach
        # ped_wait_sum / ped_wait_count / ped_wait_max are updated inside the
        # person loop above (on completed-wait events), not here per step.
        if ts is not None and ts != self._pedestrian_last_update_ts:
            for lane_id, queue_len in ped_queue.items():
                self.ped_queue_sum[lane_id] = (
                    float(self.ped_queue_sum.get(lane_id, 0.0)) + float(queue_len)
                )
                self.ped_queue_samples[lane_id] = (
                    int(self.ped_queue_samples.get(lane_id, 0)) + 1
                )
            self._pedestrian_last_update_ts = ts

    def get_ped_queue(self):
        return getattr(self, 'ped_queue', {})

    def get_ped_cumulative_wait(self):
        return getattr(self, 'ped_cumulative_wait', {})

    def get_pedestrian_profile(self):
        return {
            'queue_current': dict(getattr(self, 'ped_queue', {})),
            'wait_current': dict(getattr(self, 'ped_cumulative_wait', {})),
            'queue_sum': dict(getattr(self, 'ped_queue_sum', {})),
            'queue_samples': dict(getattr(self, 'ped_queue_samples', {})),
            'wait_sum': dict(getattr(self, 'ped_wait_sum', {})),
            'wait_count': dict(getattr(self, 'ped_wait_count', {})),
            'wait_max': dict(getattr(self, 'ped_wait_max', {})),
        }

    def _build_crossing_to_inter_map(self):
        """Map each crossing lane_id → intersection_id using traci edge endpoints."""
        self._crossing_lane_to_inter = {}
        for lane_id in self._pedestrian_lane_ids:
            edge_id = lane_id[:lane_id.rfind('_')]
            if not Intersection._CROSSING_EDGE_RE.match(edge_id):
                continue
            try:
                for jid in (self.eng.edge.getFromJunction(edge_id),
                            self.eng.edge.getToJunction(edge_id)):
                    if jid in self.id2intersection:
                        self._crossing_lane_to_inter[lane_id] = jid
                        break
            except Exception:
                pass

    # ── Vehicle fairness statistics (D2MARL three-component reward) ────────────

    @staticmethod
    def _huber_lane_penalty(max_wait, soft_limit, hard_limit, huber_delta):
        """Huber-smoothed per-lane max-wait penalty (mirrors original D2MARL)."""
        if max_wait > hard_limit:
            excess = max_wait - hard_limit
            if excess <= huber_delta:
                return 20.0 + (excess ** 2) / 50.0
            base  = 20.0 + (huber_delta ** 2) / 50.0
            slope = huber_delta / 25.0
            return base + (excess - huber_delta) * slope
        if max_wait > soft_limit:
            excess = max_wait - soft_limit
            return (excess / (hard_limit - soft_limit)) * 10.0
        return 0.0

    def _lane_vehicle_stats(self, lane_id, over_limit_threshold):
        """Return (queue_count, running_count, max_wait_sec, over_limit_count) for one lane."""
        try:
            vids = list(self.eng.lane.getLastStepVehicleIDs(lane_id))
        except Exception:
            return 0, 0, 0.0, 0
        queue_n = running_n = over_n = 0
        max_w = 0.0
        for vid in vids:
            wt = float(self.vehicle_waiting_time.get(vid, 0.0))
            if wt > 0.1:
                queue_n += 1
                if wt > max_w:
                    max_w = wt
                if wt > over_limit_threshold:
                    over_n += 1
            else:
                try:
                    if self.eng.vehicle.getSpeed(vid) > 0.1:
                        running_n += 1
                except Exception:
                    pass
        return queue_n, running_n, max_w, over_n

    def get_vehicle_stats_per_inter(self, intersection_ids,
                                    soft_limit=60.0, hard_limit=90.0,
                                    huber_delta=30.0,
                                    over_limit_threshold=60.0,
                                    penalty_cap=2000.0):
        """Per-intersection D2MARL reward components + normalised obs features.

        Returns a dict with (N,) reward arrays and (N, lane_dim) obs arrays:
          queue_arr        – total waiting vehicles
          penalty_arr      – Huber max-wait penalty (summed over lanes, capped)
          over_limit_arr   – total over-limit vehicles
          lane_running_norm     – running veh count / 10
          lane_raw_max_wait     – max_wait / hard_limit
          lane_over_limit_norm  – over_limit_count / 10
          lane_delay_burden     – (max_wait / hard_limit) * queue_count
        """
        n = len(intersection_ids)
        queue_arr      = np.zeros(n, dtype=np.float32)
        penalty_arr    = np.zeros(n, dtype=np.float32)
        over_limit_arr = np.zeros(n, dtype=np.float32)
        run_rows, mw_rows, ol_rows, db_rows = [], [], [], []

        for i, iid in enumerate(intersection_ids):
            inter = self.id2intersection.get(iid)
            run_row = mw_row = ol_row = db_row = None
            if inter is not None:
                r_l, mw_l, ol_l, db_l = [], [], [], []
                tot_q = tot_pen = tot_ol = 0.0
                for lane_id in inter.lanes:
                    q, r, mw, ol = self._lane_vehicle_stats(lane_id, over_limit_threshold)
                    tot_q   += q
                    tot_pen += self._huber_lane_penalty(mw, soft_limit, hard_limit, huber_delta)
                    tot_ol  += ol
                    r_l.append(r / 10.0)
                    mw_l.append(mw / hard_limit)
                    ol_l.append(ol / 10.0)
                    db_l.append((mw / hard_limit) * q)
                queue_arr[i]      = tot_q
                penalty_arr[i]    = min(tot_pen, penalty_cap)
                over_limit_arr[i] = tot_ol
                run_row = np.array(r_l,  dtype=np.float32)
                mw_row  = np.array(mw_l, dtype=np.float32)
                ol_row  = np.array(ol_l, dtype=np.float32)
                db_row  = np.array(db_l, dtype=np.float32)
            run_rows.append(run_row); mw_rows.append(mw_row)
            ol_rows.append(ol_row);   db_rows.append(db_row)

        # Pad None entries with zeros of the first valid shape
        lane_dim = next((len(x) for x in run_rows if x is not None), 1)
        def _fill(rows):
            return np.stack([x if x is not None else np.zeros(lane_dim, np.float32)
                             for x in rows])
        return {
            'queue_arr'           : queue_arr,
            'penalty_arr'         : penalty_arr,
            'over_limit_arr'      : over_limit_arr,
            'lane_running_norm'   : _fill(run_rows),
            'lane_raw_max_wait'   : _fill(mw_rows),
            'lane_over_limit_norm': _fill(ol_rows),
            'lane_delay_burden'   : _fill(db_rows),
        }

    def get_ped_max_wait_per_inter(self, intersection_ids):
        """Current max pedestrian wait time (seconds) per intersection."""
        n = len(intersection_ids)
        arr = np.zeros(n, dtype=np.float32)
        if not self._crossing_lane_to_inter:
            return arr
        id2idx = {iid: i for i, iid in enumerate(intersection_ids)}
        for pid, wt in self._ped_prev_wait.items():
            if wt <= 0.1:
                continue
            try:
                plid = self.eng.person.getLaneID(pid)
            except Exception:
                continue
            iid = self._crossing_lane_to_inter.get(plid)
            if iid is None:
                continue
            idx = id2idx.get(iid)
            if idx is not None and wt > arr[idx]:
                arr[idx] = float(wt)
        return arr

    def get_ped_stats_per_inter(self, intersection_ids):
        """Return (ped_queue_arr, ped_approach_arr) of shape (N,) for each intersection.

        ped_queue_arr[i]   = total pedestrians currently waiting at intersection i's crossings
        ped_approach_arr[i] = pedestrians approaching intersection i's crossings next step
        """
        n = len(intersection_ids)
        q_arr  = np.zeros(n, dtype=np.float32)
        ap_arr = np.zeros(n, dtype=np.float32)
        if not self._crossing_lane_to_inter:
            return q_arr, ap_arr
        id2idx = {iid: i for i, iid in enumerate(intersection_ids)}
        for lane_id, count in self.ped_queue.items():
            iid = self._crossing_lane_to_inter.get(lane_id)
            if iid is not None:
                idx = id2idx.get(iid)
                if idx is not None:
                    q_arr[idx] += count
        for lane_id, count in self.ped_approach.items():
            iid = self._crossing_lane_to_inter.get(lane_id)
            if iid is not None:
                idx = id2idx.get(iid)
                if idx is not None:
                    ap_arr[idx] += count
        return q_arr, ap_arr

    def step(self, action=None):
        '''
        step
        Take relative actions and update information.
        
        :param actions: actions list to be executed at all intersections at the next step
        :return: None
        '''
        # TODO: support interval != 1
        if action is not None:
            for i, intersection in enumerate(self.intersections):
                intersection.pseudo_step(action[i])
            self.step_sim()
        for intsec in self.intersections:
            intsec.observe(self.step_length, self.max_distance)
        # TODO: register vehicles here
        entering_v = self.eng.simulation.getDepartedIDList()
        for v in entering_v:
            self.inside_vehicles.update({v: self.get_current_time()})
            self.vehicle_blocked.update({v: self.eng.vehicle.getDepartDelay(v)})
        exiting_v = self.eng.simulation.getArrivedIDList()
        for v in exiting_v:
            # self.vehicles.update({v: self.get_current_time() - self.inside_vehicles[v]})
            self.vehicles.update({v: self.get_current_time() - self.inside_vehicles[v] + self.vehicle_blocked[v]})

        self._update_vehicle_waiting_profile()
        self._update_pedestrian_profile()
        self._update_infos()
        self.vehicle_trajectory, self.vehicle_maxspeed = self.get_vehicle_trajectory()
        self.run += 1


    def reset(self):
        '''
        reset
        reset information, including vehicles, vehicle_trajectory, etc.
       
        :param: None
        :return: None
        '''
        if self.run != 0:
            # TODO: test why need switch in original code
            if self.interface_flag:
                pass
                libsumo.close()
            else:
                traci.close()
        self.run = 0
        self.vehicles = dict()
        self.inside_vehicles = dict()
        # TODO: check when to close traci
        if self.interface_flag:
            libsumo.start(self.sumo_cmd)
            # # TODO: set trip info output
            self.eng = libsumo
        else:
            traci.start(self.sumo_cmd, label=self.connection_name)
            self.eng = traci.getConnection(self.connection_name)
        
        
        self.id2intersection = dict()
        self.intersections = []
        for ts in self.eng.trafficlight.getIDList():
            self.id2intersection[ts] = Intersection(ts, self, self.green_phases[ts])  # this IntSec has different phases
            self.intersections.append(self.id2intersection[ts])
        self.id2idx = {i: idx for idx,i in enumerate(self.id2intersection)}

        for intsec in self.intersections:
            intsec.observe(self.step_length, self.max_distance)
        self._update_infos()
        # TODO: check if its the problem
        entering_v = self.eng.simulation.getDepartedIDList()
        for v in entering_v:
            self.inside_vehicles.update({v: self.get_current_time()})
        self.vehicle_waiting_time = {}
        self.vehicle_cumulative_waiting_time = {}
        self.vehicle_max_single_wait = {}
        self.history_vehicles = set()
        self._waiting_last_update_ts = None
        self.ped_queue = {}
        self.ped_cumulative_wait = {}
        self.ped_queue_sum = {}
        self.ped_queue_samples = {}
        self.ped_wait_sum = {}
        self.ped_wait_count = {}
        self.ped_wait_max = {}
        self._pedestrian_lane_ids = set()
        self._pedestrian_last_update_ts = None
        self._ped_prev_wait = {}
        self._ped_lane_of = {}
        self._crossing_lane_to_inter = {}
        self._crossing_edge_ids = set()
        self.ped_approach = {}
        self.vehicle_trajectory = {}
        self.vehicle_maxspeed = {}
        self.real_delay= {}
        self.vehicle_blocked = {}
        self._update_pedestrian_profile()

    def get_current_time(self):
        '''
        get_current_time
        Get simulation time (in seconds).
        
        :param: None
        :return result: current time
        '''
        result = self.eng.simulation.getTime()
        return result

    def get_vehicles(self):
        '''
        get_vehicles
        Get all vehicle ids.
        
        :param: None
        :return: None
        '''
        result = 0
        count = 0
        for v in self.vehicles.keys():
            count += 1
            result += self.vehicles[v]
        if count == 0:
            return 0
        else:
            return result/count

    def subscribe(self, fns):
        '''
        subscribe
        Subscribe information you want to get when training the model.
        
        :param fns: information name you want to get
        :return: None
        '''
        if isinstance(fns, str):
            fns = [fns]
        for fn in fns:
            if fn in self.info_functions:
                if fn not in self.fns:
                    self.fns.append(fn)
            else:
                raise Exception(f'Info function {fn} not implemented')

    def get_info(self, info):
        '''
        get_info
        Get specific information.
        
        :param info: the name of the specific information
        :return _info: specific information
        '''
        _info = self.info[info]
        return _info

    def _update_infos(self):
        '''
        _update_infos
        Update global information after reset or each step.
        
        :param: None
        :return: None
        '''
        self.info = {}
        for fn in self.fns:
            self.info[fn] = self.info_functions[fn]()

    def get_lane_vehicle_count(self):
        '''
        get_lane_vehicle_count
        Get number of vehicles in each lane.
        
        :param: None
        :return result: number of vehicles in each lane
        '''
        result = dict()
        for intsec in self.intersections:
            for lane in intsec.lanes:
                result.update({lane: intsec.full_observation[lane]['lane_count']})
        return result

    def get_pressure(self):
        '''
        get_pressure
        Get pressure of each intersection. 
        Pressure of an intersection equals to number of vehicles that in in_lanes minus number of vehicles that in out_lanes.
        
        :param: None
        :return pressures: pressure of each intersection
        '''
        pressures = dict()
        lane_vehicles = self.get_lane_vehicle_count()
        for i in self.intersections:
            pressure = 0
            for road in i.in_roads:
                for k in i.road_lane_mapping[road]:
                    pressure += lane_vehicles[k]
            for road in i.out_roads:
                for k in i.road_lane_mapping[road]:
                    pressure -= lane_vehicles[k]
            pressures[i.id] = pressure
        return pressures
        # pass
        
    def get_segmented_lane_count(self):
        segmented_lane_counts = OrderedDict()
        segments = [0, 1/3, 2/3, 1.1]
        for i in self.intersections:
            segmented_lane_counts[i.id] = OrderedDict()
            in_lanes = []
            for road in i.in_roads:
                for k in i.road_lane_mapping[road]:
                    in_lanes.append(k)
            
            out_lanes = []
            for road in i.out_roads:
                for k in i.road_lane_mapping[road]:
                    out_lanes.append(k)

            # make sure lanes match with CityFlow
            in_lanes.sort()        
            out_lanes.sort()

            for lane in in_lanes:
                vehicles = i.full_observation[lane]['vehicles']
                segment_travelled_portions = [vehicle['position']/self.eng.lane.getLength(lane) for vehicle in vehicles]
                segmented_lane_counts[i.id][lane] = [
                    len(list(filter(lambda value: segments[segment] <= value < segments[segment+1], segment_travelled_portions)))
                    for segment in range(len(segments) - 1)
                ]
            for lane in out_lanes:
                segmented_lane_counts[i.id][lane] = [len(i.full_observation[lane]['vehicles'])]
        
        return segmented_lane_counts
    
    def get_lane_waiting_time_count(self):
        '''
        get_lane_waiting_time_count
        Get waiting time of vehicles in each lane.
        
        :param: None
        :return result: waiting time of vehicles in each lane
        '''
        result = dict()
        for intsec in self.intersections:
            for lane in intsec.lanes:
                result.update({lane: intsec.full_observation[lane]['lane_waiting_time_count']})
        return result

    def get_lane_waiting_vehicle_count(self):
        '''
        get_lane_waiting_vehicle_count
        Get number of waiting vehicles in each lane.
        
        :param: None
        :return result: number of waiting vehicles in each lane
        '''
        result = dict()
        for intsec in self.intersections:
            for lane in intsec.lanes:
                result.update({lane: intsec.full_observation[lane]['lane_waiting_count']})
        return result

    def get_cur_phase(self):
        '''
        get_cur_phase
        Get current phase of each intersection.

        :param: None
        :return result: current phase of each intersection
        '''
        result = []
        for intsec in self.intersections:
            result.append(intsec.get_current_phase())
        return result

    def get_average_travel_time(self):
        '''
        get_average_travel_time
        Get average travel time of all vehicles.
        
        :param: None
        :return tvg_time: average travel time of all vehicles
        '''
        result = 0
        count = 0
        # finished ones
        for v in self.vehicles.keys():
            count += 1
            result += self.vehicles[v]
        # in roadnet vehicles
        cur_time = self.eng.simulation.getTime()
        for i in self.eng.vehicle.getIDList():
            count += 1
            result += (cur_time - self.eng.vehicle.getDeparture(i) + self.eng.vehicle.getDepartDelay(i)) 
        # delayed in buffer
        for j in self.eng.simulation.getPendingVehicles():
            count += 1
            result += self.eng.vehicle.getDepartDelay(j)
        if count == 0:
            return 0
        else:
            return result/count


        # self.eng.vehicle.getDepartDelay(1)
        return tvg_time

    def get_average_travel_time_total(self):
        '''delay added'''
        self.eng.simulation.getaRRIVEDidList()
        print(1)
        return 1


    def get_lane_vehicles(self):
        '''
        get_lane_vehicles
        Get vehicles' id of each lane.

        :param: None
        :return vehicle_lane: vehicles' id of each lane
        '''
        result = dict()
        for inter in self.intersections:
            for key in inter.full_observation.keys():
                result.update({key: inter.full_observation[key]})
        return result

    def get_lane_queue_length(self):
        '''
        get_lane_queue_length
        Get queue length of all lanes in the traffic network.
        
        :param: None
        :return result: queue length of all lanes
        '''
        #TODO: CHECK DEFINATION
        result = dict()
        for inter in self.intersections:
            for key in inter.full_observation.keys():
                result.update({key: inter.full_observation[key]['queue_length']})
        return result

    def get_lane_delay(self):
        '''
        get_lane_delay
        Get approximate delay of each lane. 
        Approximate delay of each lane equals to (1 - lane_avg_speed)/lane_speed_limit.
        
        :param: None
        :return lane_delay: approximate delay of each lane
        '''
        # the delay of each lane: 1 - lane_avg_speed/speed_limit
        # set speed limit to 11.11 by default
        lane_vehicles = self.get_lane_vehicles()
        lane_delay = dict()
        for key in lane_vehicles.keys():
            vehicles = lane_vehicles[key]['vehicles']
            lane_vehicle_count = len(vehicles)
            lane_avg_speed = 0.0
            speed_limit = self.eng.lane.getMaxSpeed(key)
            for vehicle in vehicles:
                speed = vehicle['speed']
                lane_avg_speed += speed
            if lane_vehicle_count == 0:
                lane_avg_speed = speed_limit
            else:
                lane_avg_speed /= lane_vehicle_count
            lane_delay[key] = 1 - lane_avg_speed / speed_limit
        return lane_delay

    # def get_plan_depart_time(self):
    #     """
    #     Get planned depart time for all vehicles appeared in sumo.rou.xml file.
    #     In SUMO and Cityflow, travel time = arriving time-planned depart time.
    #     Note: Not real depart time, but planned depart time.
    #     return: planned depart time of all vehicles.
    #     """
    #     vehicles_all = dict()
    #     tree = ET.parse(self.route)
    #     root = tree.getroot()
    #     vehicles_all.update({obj.attrib['id']: int(float(obj.attrib['depart'])) \
    #         for obj in root.iter('vehicle')})
    #     return vehicles_all

    def get_cur_throughput(self):
        '''
        get_cur_throughput
        Get vehicles' count in the whole roadnet at current step.

        :param: None
        :return throughput: throughput in the whole roadnet at current step
        '''
        throughput = len(self.vehicles)
        # TODO: check if only trach left cars
        return throughput

    def get_vehicle_lane(self):
        '''
        get_vehicle_lane
        Get current lane id and max speed of each vehicle that is running.

        :param: None
        :return vehicle_lane: current lane id of each vehicle
        :return vehicle_maxspeed: max speed of each vehicle
        '''
        # get the current lane of each vehicle. {vehicle_id: lane_id}
        vehicle_lane = {}
        for lane in self.all_lanes:
            vehicles = 	self.eng.lane.getLastStepVehicleIDs(lane)
            for vehicle in vehicles:
                vehicle_lane[vehicle] = lane
                self.vehicle_maxspeed[(vehicle,lane)] = self.eng.vehicle.getAllowedSpeed(vehicle)
        return vehicle_lane, self.vehicle_maxspeed

    def get_vehicle_trajectory(self):
        '''
        get_vehicle_trajectory
        Get trajectory of vehicles that have entered in roadnet, including vehicle_id, enter time, leave time or current time.
        
        :param: None
        :return vehicle_trajectory: trajectory of vehicles that have entered in roadnet
        :return vehicle_maxspeed: max speed of each vehicle that have entered in roadnet
        '''
        # lane_id and time spent on the corresponding lane that each vehicle went through
        vehicle_lane, self.vehicle_maxspeed = self.get_vehicle_lane() # get vehicles on tne roads except turning
        vehicles = list(self.eng.vehicle.getIDList())
        # vehicles = [x for x in vehicle_lane]
        for vehicle in vehicles:
            if vehicle not in self.vehicle_trajectory:
                self.vehicle_trajectory[vehicle] = [[vehicle_lane[vehicle], int(self.eng.simulation.getTime()), 0]]
            else:
                if vehicle not in vehicle_lane.keys(): # vehicle is turning
                    continue
                if vehicle_lane[vehicle] == self.vehicle_trajectory[vehicle][-1][0]: # vehicle is running on the same lane 
                    self.vehicle_trajectory[vehicle][-1][2] += 1
                else: # vehicle has changed the lane
                    self.vehicle_trajectory[vehicle].append(
                        [vehicle_lane[vehicle], int(self.eng.simulation.getTime()), 0])
        return self.vehicle_trajectory, self.vehicle_maxspeed

    def get_real_delay(self):
        '''
        get_real_delay
        Calculate average real delay. 
        Real delay of a vehicle is defined as the time a vehicle has traveled within the environment minus the expected travel time.
        
        :param: None
        :return avg_delay: average real delay of all vehicles
        '''
        self.vehicle_trajectory, self.vehicle_maxspeed = self.get_vehicle_trajectory()
        for v in self.vehicle_trajectory:
            # get road level routes of vehicle
            routes = self.vehicle_trajectory[v] # lane_level
            for idx, lane in enumerate(routes):
                speed = min(self.eng.lane.getMaxSpeed(lane[0]), self.vehicle_maxspeed[(v,lane[0])])
                lane_length = self.eng.lane.getLength(lane[0])
                if idx == len(routes)-1: # the last lane
                    # judge whether the vehicle run over the whole lane.
                    lane_length = self.eng.vehicle.getLanePosition(v) if v in self.eng.vehicle.getIDList() else lane_length
                planned_tt = float(lane_length)/speed
                real_delay = lane[-1] - planned_tt if lane[-1]>planned_tt else 0.
                if v not in self.real_delay.keys():
                    self.real_delay[v] = real_delay
                else:
                    self.real_delay[v] += real_delay

        avg_delay = 0.
        count = 0
        for dic in self.real_delay.items():
            avg_delay += dic[1]
            count += 1
        avg_delay = avg_delay / count
        return avg_delay
