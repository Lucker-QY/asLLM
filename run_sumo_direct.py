"""Entrypoint for the LLM-as-controller traffic-signal test run."""

import os
import task
import trainer
import agent
import dataset
from common import interface
from common.registry import Registry
import time
import argparse
import logging
from utils.logger import build_config, setup_logging

import torch
import faulthandler


_GPU_REPORTED = False


_PED_LEVEL_TO_SHORT = {
    "none": "pednone",
    "light": "ped36",
    "medium": "ped24",
    "heavy": "ped12",
}
_PED_LEVEL_TO_PERIOD = {
    "none": None,
    "light": 36.0,
    "medium": 24.0,
    "heavy": 12.0,
}


def build_parser():
    parser = argparse.ArgumentParser(description='Run SUMO direct experiment')
    parser.add_argument('--thread_num', type=int, default=8, help='number of threads')
    parser.add_argument('--ngpu', type=str, default="0", help='gpu to be used')
    parser.add_argument('--prefix', type=str, default='report',
                        help="the number of prefix in this running process")
    parser.add_argument('--seed', type=int, default=None, help="seed for pytorch backend")
    parser.add_argument('--debug', type=bool, default=False)
    parser.add_argument('--interface', type=str, default="libsumo", choices=['libsumo', 'traci'],
                        help="interface type")

    parser.add_argument('-t', '--task', type=str, default="llm_tsc",
                        help="task type to run")
    parser.add_argument('-a', '--agent', type=str, default="llm_controller",
                        help="agent type (LLM-as-controller)")
    parser.add_argument('-n', '--network', type=str, default="sumo_gaus4x4_ped",
                        help="network name")
    parser.add_argument('-d', '--dataset', type=str, default='onfly',
                        help='type of dataset in training process')

    parser.add_argument('--roadnet', type=str, default=None,
                        choices=['hangzhou4x4', 'newyork16x3'],
                        help='Logical roadnet name. Used together with --weather_type / '
                             '--ped_flow_level to assemble a generated scenario_id.')
    parser.add_argument('--weather_type', type=str, default=None,
                        choices=['clear', 'rainy', 'snowy'])
    parser.add_argument('--ped_flow_level', type=str, default=None,
                        choices=['none', 'light', 'medium', 'heavy'])
    parser.add_argument('--ped_flow_period', type=float, default=None,
                        help='(Optional) override pedestrian period; informational only.')
    parser.add_argument('--scenario_id', type=str, default=None,
                        help='Explicit generated scenario id (overrides roadnet/weather/ped). '
                             'When set, this is used as --network.')
    return parser


def _resolve_scenario_id(a):
    # --ped_flow_period is informational only; the actual ped XML is selected
    # via --ped_flow_level. Reject mismatched combos so users don't think
    # passing an arbitrary period value will change the simulation.
    if a.ped_flow_period is not None and a.ped_flow_level is not None:
        expected = _PED_LEVEL_TO_PERIOD[a.ped_flow_level]
        if expected != a.ped_flow_period:
            raise SystemExit(
                f"--ped_flow_period={a.ped_flow_period} does not match "
                f"--ped_flow_level={a.ped_flow_level} (expected {expected}). "
                f"Period is derived from level; only pass --ped_flow_period for "
                f"sanity-checking the resolved value."
            )

    if a.scenario_id:
        return a.scenario_id
    if a.roadnet and a.weather_type and a.ped_flow_level:
        return (
            f"sumo_{a.roadnet}_{a.weather_type}_"
            f"{_PED_LEVEL_TO_SHORT[a.ped_flow_level]}"
        )
    return None


def prepare_args(args):
    global _GPU_REPORTED
    _resolved = _resolve_scenario_id(args)
    if _resolved:
        args.network = _resolved
        args.scenario_id = _resolved
    os.environ["CUDA_VISIBLE_DEVICES"] = args.ngpu

    print(
        f"[scenario] task={args.task} agent={args.agent} "
        f"network={args.network} seed={args.seed}")

    if torch.cuda.is_available() and not _GPU_REPORTED:
        num_gpus = torch.cuda.device_count()
        print(
            f"[runtime] CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')} "
            f"gpu_count={num_gpus}")
        for i in range(num_gpus):
            print(f"[runtime] gpu{i}={torch.cuda.get_device_name(i)}")
        _GPU_REPORTED = True
    elif not torch.cuda.is_available() and not _GPU_REPORTED:
        print("No GPUs available. Running on CPU.")
        _GPU_REPORTED = True
    return args


class Runner:
    def __init__(self, pArgs, logging_level=logging.INFO):
        """
        instantiate runner object with processed config and register config into Registry class
        """
        self.logging_level = logging_level
        self.config, self.duplicate_config = build_config(pArgs)
        self.config_registry()

    def config_registry(self):
        """
        Register config into Registry class
        """

        interface.Command_Setting_Interface(self.config)
        interface.Logger_param_Interface(self.config)  # register logger path

        task_name = self.config.get('command', {}).get('task', '')
        if task_name != 'llm_tsc':
            raise ValueError(
                "This entrypoint only supports '-t llm_tsc'.")
        self.config['command']['world'] = 'sumo'
        interface.World_param_Interface(self.config)
        if self.config['model'].get('graphic', False):
            param = Registry.mapping['world_mapping']['setting'].param
            roadnet_file = param.get('convertroadnetFile') or param['roadnetFile']
            roadnet_path = os.path.join(param['dir'], roadnet_file)
            interface.Graph_World_Interface(roadnet_path)
        interface.Logger_path_Interface(self.config)
        # make output dir if not exist
        if not os.path.exists(Registry.mapping['logger_mapping']['path'].path):
            os.makedirs(Registry.mapping['logger_mapping']['path'].path)
        interface.Trainer_param_Interface(self.config)
        interface.ModelAgent_param_Interface(self.config)

        # Propagate CLI --seed into the world cfg so SUMO actually receives it
        # via --seed (see world/world_sumo.py). Without this, every run would
        # use the cfg's static seed regardless of the CLI flag.
        cmd_seed = self.config.get('command', {}).get('seed')
        if cmd_seed is not None:
            Registry.mapping['world_mapping']['setting'].param['seed'] = cmd_seed

    def run(self):
        start_time = time.time()
        logger = setup_logging(self.logging_level)
        try:
            self.trainer = Registry.mapping['trainer_mapping'] \
                [Registry.mapping['command_mapping']['setting'].param['task']](logger, self.config)
            self.task = Registry.mapping['task_mapping'] \
                [Registry.mapping['command_mapping']['setting'].param['task']](self.trainer)
            self.task.run()
            logger.info(f"Total time taken: {time.time() - start_time}")
        except Exception as e:
            logger.error(f"An error occurred during run: {e}", exc_info=True)
            logger.info(f"Total time taken: {time.time() - start_time}")
            raise



def run_args(args, logging_level=None):
    logging_level = logging_level or (logging.DEBUG if args.debug else logging.INFO)
    test = Runner(args, logging_level=logging_level)
    faulthandler.enable()
    test.run()
    return test


def main(argv=None):
    args = build_parser().parse_args(argv)
    prepare_args(args)
    return run_args(args)


if __name__ == '__main__':
    main()
