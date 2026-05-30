#!/usr/bin/env python3
"""
Generate weather x pedestrian-flow experiment scenarios for SUMO.

For each (roadnet, weather, ped_flow_level):
  1) Derive a vehicle .rou.xml with vType pkw replaced by the weather's params.
  2) Derive a pedestrian .rou.xml with all <personFlow period="..."> rewritten
     to the chosen flow period (skip when ped_flow_level == "none").
  3) Write a .sumocfg referencing those derived routes (no ped route when none).
  4) Write configs/sim/<scenario_id>.cfg with full scenario metadata.

Run:
  python tools/build_sumo_experiment_scenarios.py
"""

from __future__ import annotations

import json
import os
import re
import shutil
from pathlib import Path
from xml.etree import ElementTree as ET


REPO_ROOT = Path(__file__).resolve().parent.parent

WEATHERS = {
    "clear": {
        "weather_intensity": 0,
        "vehicle_params": {
            "accel": "2.0",
            "decel": "4.5",
            "emergencyDecel": "9.0",
            "startupDelay": "0.0",
        },
    },
    "rainy": {
        "weather_intensity": 1,
        "vehicle_params": {
            "accel": "0.75",
            "decel": "3.5",
            "emergencyDecel": "4.0",
            "startupDelay": "0.25",
        },
    },
    "snowy": {
        "weather_intensity": 2,
        "vehicle_params": {
            "accel": "0.5",
            "decel": "1.5",
            "emergencyDecel": "2.0",
            "startupDelay": "0.5",
        },
    },
}

PED_LEVELS = {
    "none": None,
    "light": 36.0,
    "medium": 24.0,
    "heavy": 12.0,
}

SCENARIOS = {
    "hangzhou4x4": {
        "raw_dir": "data/raw_data/hangzhou_4x4_gudang_18041610_1h",
        "base_route": "hangzhou_4x4_gudang_18041610_1h.rou.xml",
        "ped_base_route": "pedestrians_4x4.rou.xml",
        "ped_net": "hangzhou_4x4_gudang_18041610_1h_ped.net.xml",
        "convert_roadnet": "roadnet_4X4.json",
        "convert_flow": "hangzhou_4x4_gudang_18041610_1h.json",
    },
    "newyork16x3": {
        "raw_dir": "data/raw_data/newyork_16x3",
        "base_route": "anon_16_3_newyork_real.rou.xml",
        "ped_base_route": "pedestrians_anon_16_3_newyork_real.rou.xml",
        "ped_net": "newyork_16x3_ped.net.xml",
        "convert_roadnet": "roadnet_16_3.json",
        "convert_flow": "anon_16_3_newyork_real.json",
    },
}


VTYPE_PKW_RE = re.compile(r'(<vType\b[^>]*\bid="pkw"[^>]*/>)')
PERIOD_RE = re.compile(r'period="[0-9.]+"')


def _ped_period_for(level: str):
    return PED_LEVELS[level]


def _ped_flow_level_short(level: str) -> str:
    if level == "none":
        return "pednone"
    period = PED_LEVELS[level]
    return f"ped{int(period)}"


def _scenario_id(network: str, weather: str, ped_level: str) -> str:
    return f"sumo_{network}_{weather}_{_ped_flow_level_short(ped_level)}"


def _replace_pkw_vtype(xml_text: str, params: dict) -> str:
    """Replace (or insert) the active <vType id="pkw" .../> declaration.

    Existing route files have multiple commented-out variants and one active one.
    We replace only the active (non-commented) declaration and preserve length /
    width / minGap / maxSpeed if already present.
    """

    new_attrs = (
        f'length="5.0" width="2.0" minGap="2.5" maxSpeed="11.111" '
        f'accel="{params["accel"]}" decel="{params["decel"]}" '
        f'emergencyDecel="{params["emergencyDecel"]}" '
        f'startupDelay="{params["startupDelay"]}"'
    )
    new_tag = f'<vType id="pkw" {new_attrs}/>'

    # Mask comments out so we don't match commented vTypes.
    comments = []

    def _stash(m):
        comments.append(m.group(0))
        return f"\x00COMMENT{len(comments)-1}\x00"

    masked = re.sub(r"<!--.*?-->", _stash, xml_text, flags=re.DOTALL)

    matches = list(VTYPE_PKW_RE.finditer(masked))
    if matches:
        m = matches[0]
        masked = masked[:m.start()] + new_tag + masked[m.end():]
    else:
        # no active pkw vType: insert just inside <routes ...>
        masked = re.sub(r"(<routes\b[^>]*>)", r"\1\n\t\t" + new_tag, masked, count=1)

    # Restore comments.
    def _unstash(m):
        return comments[int(m.group(1))]

    return re.sub(r"\x00COMMENT(\d+)\x00", _unstash, masked)


def _replace_personflow_period(xml_text: str, period: float) -> str:
    return PERIOD_RE.sub(f'period="{period}"', xml_text)


def _write_sumocfg(
    out_path: Path, net_file: str, veh_route: str, ped_route: str | None
):
    routes = veh_route if ped_route is None else f"{veh_route},{ped_route}"
    content = f"""<?xml version='1.0' encoding='utf-8'?>
<configuration>
\t<input>
\t\t<net-file value="{net_file}"/>
\t\t<route-files value="{routes}"/>
\t</input>
\t<processing>
\t\t<pedestrian.model value="striping"/>
\t</processing>
\t<time>
\t\t<begin value="0"/>
\t\t<end value="3600"/>
\t</time>
</configuration>
"""
    out_path.write_text(content)


def _write_scenario_cfg(
    out_path: Path,
    *,
    network: str,
    scenario_id: str,
    weather: str,
    weather_intensity: int,
    vehicle_params: dict,
    ped_level: str,
    ped_period,
    raw_dir: str,
    sumocfg_rel: str,
    net_rel: str,
    veh_route_rel: str,
    ped_route_rel: str | None,
    convert_roadnet_rel: str,
    convert_flow_rel: str,
):
    payload = {
        "network": network,
        "scenario_id": scenario_id,
        "roadnet_name": network,

        "weather_type": weather,
        "weather_intensity": weather_intensity,
        "weather_vehicle_params": vehicle_params,

        "ped_enabled": ped_level != "none",
        "ped_flow_level": ped_level,
        "ped_flow_period": ped_period,

        "interval": 1.0,
        "seed": 0,
        "dir": "data/",
        "combined_file": sumocfg_rel,
        "roadnetFile": net_rel,
        "flowFile": veh_route_rel,
        "pedestrianFile": ped_route_rel,
        "convertroadnetFile": convert_roadnet_rel,
        "convertflowFile": convert_flow_rel,
        "no_warning": True,
        "name": scenario_id,
        "yellow_length": 3,
        "gui": False,
        "roadnetLogFile": f"output_data/tsc/cityflow_presslight/{scenario_id}/replay/replay_log.json",
        "replayLogFile": f"output_data/tsc/cityflow_presslight/{scenario_id}/replay/replay_log.txt",
    }
    out_path.write_text(json.dumps(payload, indent=2))


def build_scenarios():
    written = []
    for network, spec in SCENARIOS.items():
        raw_dir = REPO_ROOT / spec["raw_dir"]
        gen_dir = raw_dir / "generated"
        gen_dir.mkdir(exist_ok=True)

        base_veh_path = raw_dir / spec["base_route"]
        base_ped_path = raw_dir / spec["ped_base_route"]
        ped_net_path = raw_dir / spec["ped_net"]
        if not base_veh_path.exists():
            raise FileNotFoundError(base_veh_path)
        if not base_ped_path.exists():
            raise FileNotFoundError(base_ped_path)
        if not ped_net_path.exists():
            raise FileNotFoundError(ped_net_path)

        base_veh_xml = base_veh_path.read_text()
        base_ped_xml = base_ped_path.read_text()

        for weather, w_spec in WEATHERS.items():
            for ped_level in PED_LEVELS:
                sid = _scenario_id(network, weather, ped_level)

                # 1) vehicle route XML
                veh_xml = _replace_pkw_vtype(base_veh_xml, w_spec["vehicle_params"])
                veh_out = gen_dir / f"{sid}.veh.rou.xml"
                veh_out.write_text(veh_xml)

                # 2) pedestrian route XML (only when ped_level != "none")
                ped_period = _ped_period_for(ped_level)
                ped_out_rel = None
                if ped_period is not None:
                    ped_xml = _replace_personflow_period(base_ped_xml, ped_period)
                    ped_out = gen_dir / f"{sid}.ped.rou.xml"
                    ped_out.write_text(ped_xml)
                    ped_out_rel_to_raw = ped_out.name
                    ped_out_rel = f"{spec['raw_dir']}/generated/{ped_out.name}"

                # 3) sumocfg (relative to raw_dir/generated for net/route paths)
                # net file lives one level up; reference with relative path.
                net_rel_for_cfg = f"../{spec['ped_net']}"
                veh_rel_for_cfg = veh_out.name
                ped_rel_for_cfg = (
                    None if ped_period is None else f"{sid}.ped.rou.xml"
                )
                sumocfg_path = gen_dir / f"{sid}.sumocfg"
                _write_sumocfg(
                    sumocfg_path,
                    net_file=net_rel_for_cfg,
                    veh_route=veh_rel_for_cfg,
                    ped_route=ped_rel_for_cfg,
                )

                # 4) configs/sim/<sid>.cfg
                # NOTE: paths in the cfg are relative to "dir" ("data/"), so we
                # strip the leading "data/" from every path. world_sumo joins
                # dir + path; double-prefixing ("data/data/...") would break.
                raw_dir_rel = spec["raw_dir"][len("data/"):]  # e.g. raw_data/...
                ped_route_rel_for_cfg = (
                    None if ped_out_rel is None
                    else f"{raw_dir_rel}/generated/{ped_out.name}"
                )
                cfg_out = REPO_ROOT / "configs" / "sim" / f"{sid}.cfg"
                _write_scenario_cfg(
                    cfg_out,
                    network=network,
                    scenario_id=sid,
                    weather=weather,
                    weather_intensity=w_spec["weather_intensity"],
                    vehicle_params=w_spec["vehicle_params"],
                    ped_level=ped_level,
                    ped_period=ped_period,
                    raw_dir=spec["raw_dir"],
                    sumocfg_rel=f"{raw_dir_rel}/generated/{sumocfg_path.name}",
                    net_rel=f"{raw_dir_rel}/{spec['ped_net']}",
                    veh_route_rel=f"{raw_dir_rel}/generated/{veh_out.name}",
                    ped_route_rel=ped_route_rel_for_cfg,
                    convert_roadnet_rel=f"{raw_dir_rel}/{spec['convert_roadnet']}",
                    convert_flow_rel=f"{raw_dir_rel}/{spec['convert_flow']}",
                )

                written.append(sid)

    return written


if __name__ == "__main__":
    sids = build_scenarios()
    print(f"Generated {len(sids)} scenarios:")
    for s in sids:
        print(f"  {s}")
