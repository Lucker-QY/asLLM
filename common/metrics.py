import numpy as np


class Metrics(object):
    '''
    Register Metric for evaluating model performance. Currently support reward, queue length, delay(approximate or real), throughput and travel time. 
    - Average travel time (travel time): The average time that each vehicle spent on traveling within 
    the network, including waiting time and actual travel time. A smaller travel time means the better performance.
    - Queue length (queue): The average queue length over time, where the queue length at time t 
    is the sum of the number of vehicles waiting on lanes. A smaller queue length means the better performance.
    - Approximated delay (delay): Averaged difference between the current speed of vehicle and the 
    maximum speed limit of this lane over all vehicles, calculated from 1 - (sum_i^n(v_i)/(n*v_max)), where n is the 
    number of vehicles on the lane, v_i is the speed of vehicle i and v_max is the maximum allowed speed. 
    A smaller delay means the better performance.
    - Throughput: Number of vehicles that have finished their trips until current simulation step. A larger
    throughput means the better performance.
    '''
    def __init__(self, lane_metrics, world_metrics, world, agents, wait_threshold_sec=120.0):
        # must take record of rewards
        self.world = world
        self.agents = agents
        self.decision_num = 0
        self.wait_threshold_sec = float(wait_threshold_sec)
        self.lane_metric_List = lane_metrics
        self.lane_metrics = dict()
        self.lane_metrics['rewards'] =  np.array([0 for _ in range(len(self.world.intersections))], dtype=np.float32)
        self.lane_metrics.update({k : np.array([0 for _ in range(len(self.world.intersections))], dtype=np.float32) for k in self.lane_metric_List})
        self.world_metrics = world_metrics

    def update(self, rewards=None):
        '''
        update
        Recalculate metrics.

        :param rewards: reward name
        :return: None
        '''
        if rewards is not None:
            self.lane_metrics['rewards'] += rewards.flatten()
        if 'delay' in self.lane_metrics.keys():
            self.lane_metrics['delay'] += (np.stack(np.array(
                [ag.get_delay() for ag in self.agents], dtype=np.float32))).flatten()
        if 'queue' in self.lane_metrics.keys():
            cur_queue = (np.stack(np.array(
                [ag.get_queue() for ag in self.agents], dtype=np.float32))).flatten()
            self.lane_metrics['queue'] += cur_queue
            # ===== 扩展指标：max queue & queue variance（公平性） =====
            if not hasattr(self, '_queue_history'):
                self._queue_history = []
            self._queue_history.append(cur_queue.copy())
        self.decision_num += 1

    def clear(self):
        '''
        clear
        Reset metrics.

        :param: None
        :return: None
        '''
        self.lane_metrics['rewards'] =  np.array([0 for _ in range(len(self.world.intersections))], dtype=np.float32)
        self.lane_metrics = {k : np.array([0 for _ in range(len(self.world.intersections))], dtype=np.float32) for k in self.lane_metric_List}
        self.decision_num = 0
        self._queue_history = []

    def delay(self):
        '''
        delay
        Calculate vehicle delay.

        :param: None
        :return: real delay or approximate delay
        '''
        # real_delay
        if 'delay' not in self.lane_metrics.keys():
            return self.world.get_real_delay()
        
        # apx_delay
        else:
            try:
                result = self.lane_metrics['delay']
                return np.sum(result) / (self.decision_num * len(self.world.intersections))
            except KeyError:
                print(('apx delay is not recorded in lane_metrics, please add it into the list'))
                return None

    # def lane_delay(self):
    #     try:
    #         result = self.lane_metrics['delay']
    #         return result / self.decision_num 
    #     except KeyError:
    #         print('lane delay is not recorded in lane_metrics, please add it into the list')
    #         return None

    def queue(self):
        '''
        queue
        Calculate total queue length of all lanes.

        :param: None
        :return: total queue length
        '''
        try:
            result = self.lane_metrics['queue']
            return np.sum(result) / (self.decision_num * len(self.world.intersections))
        except KeyError:
            print('queue in not recorded in lane_metrics, please add it into the list')
            return None

    def lane_queue(self):
        '''
        lane_queue
        Calculate average queue length of lanes.

        :param: None
        :return: average queue length of lanes
        '''
        try:
            result = self.lane_metrics['queue']
            return result / self.decision_num
        except KeyError:
            print(('queue in not recorded in lane_metrics, please add it into the list'))
            return None

    def rewards(self):
        '''
        rewards
        Calculate total rewards of all lanes.

        :param: None
        :return: total rewards
        '''
        result = self.lane_metrics['rewards']
        return np.sum(result) / self.decision_num
    
    def lane_rewards(self):
        '''
        lane_rewards
        Calculate average reward of lanes.

        :param: None
        :return: average reward of lanes
        '''
        result = self.lane_metrics['rewards']
        return result / self.decision_num
    
    def throughput(self):
        '''
        throughput
        Calculate throughput.

        :param: None
        :return: current throughput
        '''
        return self.world.get_cur_throughput()
    
    def real_average_travel_time(self):
        '''
        real_average_travel_time
        Calculate average travel time.

        :param: None
        :return: average_travel_time
        '''
        return self.world.get_average_travel_time()

    # ================================================================
    # 扩展指标（多样化评估）
    # ================================================================
    def max_queue(self):
        if not getattr(self, '_queue_history', None):
            return 0.0
        return float(np.max(np.stack(self._queue_history)))

    def queue_variance(self):
        """路口间平均队列长度的方差（公平性指标，越小越公平）"""
        if not getattr(self, '_queue_history', None):
            return 0.0
        per_ints_avg = np.mean(np.stack(self._queue_history), axis=0)
        if per_ints_avg.size == 0:
            return 0.0
        return float(np.var(per_ints_avg))

    def queue_fairness_jain(self):
        """Jain's fairness index，[1/N, 1]，1=完全公平"""
        if not getattr(self, '_queue_history', None):
            return 0.0
        per_ints_avg = np.mean(np.stack(self._queue_history), axis=0)
        s = np.sum(per_ints_avg)
        if s <= 0:
            return 1.0
        n = per_ints_avg.size
        return float((s ** 2) / (n * np.sum(per_ints_avg ** 2) + 1e-8))

    def throughput_rate(self):
        """单位 decision 的通过车辆数"""
        thr = self.world.get_cur_throughput()
        if self.decision_num <= 0:
            return 0.0
        return float(thr) / max(1, self.decision_num)

    def _wait_profiles(self):
        if hasattr(self.world, 'get_vehicle_waiting_profile'):
            profile = self.world.get_vehicle_waiting_profile()
            current = profile.get('current', {}) or {}
            cumulative = profile.get('cumulative', {}) or {}
            max_single = profile.get('max_single', {}) or {}
            history = profile.get('history_vehicles', set()) or set()
            history = set(history)
            history.update(cumulative.keys())
            history.update(max_single.keys())
            return current, cumulative, max_single, history
        return {}, {}, {}, set()

    @staticmethod
    def _gini(values):
        arr = np.asarray(values, dtype=np.float64).flatten()
        if arr.size == 0:
            return 0.0
        arr = np.maximum(arr, 0.0)
        total = arr.sum()
        if total <= 0:
            return 0.0
        arr = np.sort(arr)
        n = arr.size
        index = np.arange(1, n + 1, dtype=np.float64)
        return float((2.0 * np.sum(index * arr)) / (n * total) - (n + 1.0) / n)

    def vehicles_seen(self):
        _, _, _, history = self._wait_profiles()
        return int(len(history))

    def max_single_wait(self):
        _, _, max_single, _ = self._wait_profiles()
        if not max_single:
            return 0.0
        return float(max(max_single.values()))

    def single_wait_over_threshold_count(self):
        _, _, max_single, _ = self._wait_profiles()
        threshold = self.wait_threshold_sec
        return int(sum(1 for v in max_single.values() if float(v) > threshold))

    def single_wait_over_threshold_rate(self):
        total = self.vehicles_seen()
        if total <= 0:
            return 0.0
        return float(self.single_wait_over_threshold_count()) / float(total)

    def total_cumulative_wait(self):
        _, cumulative, _, _ = self._wait_profiles()
        if not cumulative:
            return 0.0
        return float(np.sum(np.asarray(list(cumulative.values()), dtype=np.float64)))

    def wait_gini(self):
        _, cumulative, _, history = self._wait_profiles()
        if not history:
            return 0.0
        values = [float(cumulative.get(vehicle, 0.0)) for vehicle in history]
        return self._gini(values)

    def ped_queue_mean(self):
        """行人等待过街队列均值（跨所有 crossing 平均）。"""
        profile = self._pedestrian_profile()
        if profile:
            queue_sum = profile.get('queue_sum', {})
            samples = profile.get('queue_samples', {})
            values = [
                float(total) / max(1, int(samples.get(lane_id, 0)))
                for lane_id, total in queue_sum.items()
                if int(samples.get(lane_id, 0)) > 0
            ]
            if values:
                return float(np.mean(values))
        q = getattr(self.world, 'ped_queue', {})
        if not q:
            return 0.0
        return float(np.mean(list(q.values())))

    def ped_wait_mean(self):
        """行人平均单次等待时长（秒/次），按 crossing 均值。

        与 ped_queue_mean（排队人数/步）不同：
        - ped_queue_mean: 每个路口每步平均有几人在等
        - ped_wait_mean:  每次等待事件平均持续多少秒（从停下到启动）
        """
        profile = self._pedestrian_profile()
        if profile:
            wait_sum = profile.get('wait_sum', {})
            wait_count = profile.get('wait_count', {})
            values = [
                float(total) / max(1, int(wait_count.get(lane_id, 0)))
                for lane_id, total in wait_sum.items()
                if int(wait_count.get(lane_id, 0)) > 0
            ]
            if values:
                return float(np.mean(values))
        w = getattr(self.world, 'ped_cumulative_wait', {})
        if not w:
            return 0.0
        return float(np.mean(list(w.values())))

    def ped_wait_max(self):
        profile = self._pedestrian_profile()
        if profile:
            wait_max = profile.get('wait_max', {})
            if wait_max:
                return float(max(wait_max.values()))
        w = getattr(self.world, 'ped_cumulative_wait', {})
        if not w:
            return 0.0
        return float(max(w.values()))

    def ped_fairness_jain(self):
        """行人 Jain 公平性指数（按 crossing 的等待时间分布）。"""
        profile = self._pedestrian_profile()
        if profile:
            wait_sum = profile.get('wait_sum', {})
            samples = profile.get('queue_samples', {})
            values = [
                float(total) / max(1, int(samples.get(lane_id, 0)))
                for lane_id, total in wait_sum.items()
                if int(samples.get(lane_id, 0)) > 0
            ]
            if values:
                arr = np.asarray(values, dtype=np.float64)
                s = arr.sum()
                if s <= 0:
                    return 1.0
                n = arr.size
                return float((s ** 2) / (n * np.sum(arr ** 2) + 1e-8))
        w = getattr(self.world, 'ped_cumulative_wait', {})
        if not w:
            return 1.0
        arr = np.asarray(list(w.values()), dtype=np.float64)
        s = arr.sum()
        if s <= 0:
            return 1.0
        n = arr.size
        return float((s ** 2) / (n * np.sum(arr ** 2) + 1e-8))

    def _pedestrian_profile(self):
        if not hasattr(self.world, 'get_pedestrian_profile'):
            return None
        try:
            profile = self.world.get_pedestrian_profile()
        except Exception:
            return None
        return profile or None

    def metric_dict(self):
        """一次性输出所有指标，便于日志/对比实验"""
        try:
            delay_val = self.delay()
        except Exception:
            delay_val = None
        return {
            'travel_time': float(self.real_average_travel_time()),
            'rewards': float(self.rewards()) if self.decision_num > 0 else 0.0,
            'queue_avg': float(self.queue()) if self.decision_num > 0 else 0.0,
            'queue_max': self.max_queue(),
            'queue_var': self.queue_variance(),
            'fairness_jain': self.queue_fairness_jain(),
            'delay': float(delay_val) if delay_val is not None else 0.0,
            'throughput': int(self.throughput()),
            'throughput_rate': self.throughput_rate(),
            'vehicles_seen': self.vehicles_seen(),
            'max_single_wait': self.max_single_wait(),
            'single_wait_over_threshold_count': self.single_wait_over_threshold_count(),
            'single_wait_over_threshold_rate': self.single_wait_over_threshold_rate(),
            'total_cumulative_wait': self.total_cumulative_wait(),
            'wait_gini': self.wait_gini(),
            'ped_queue_mean': self.ped_queue_mean(),
            'ped_wait_mean': self.ped_wait_mean(),
            'ped_wait_max': self.ped_wait_max(),
            'ped_fairness_jain': self.ped_fairness_jain(),
        }
