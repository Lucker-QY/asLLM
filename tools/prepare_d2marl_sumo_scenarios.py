#!/usr/bin/env python3
"""Prepare D2MARL Jinan/Newyork scenarios for JL-GAT SUMO runs.

Run this on the server from the JL-GAT repository root after syncing files.
It converts the copied CityFlow roadnets/flows to SUMO, then creates separate
pedestrian variants without modifying the non-pedestrian source files.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace


@dataclass(frozen=True)
class Scenario:
    name: str
    network: str
    roadnet: str
    sumo_base: str
    flows: tuple[str, ...]


SCENARIOS = (
    Scenario(
        name="jinan_3x4",
        network="jinan3x4",
        roadnet="roadnet_3_4.json",
        sumo_base="jinan_3x4",
        flows=(
            "anon_3_4_jinan_real.json",
            "anon_3_4_jinan_real_2000.json",
            "anon_3_4_jinan_real_2500.json",
        ),
    ),
    Scenario(
        name="newyork_16x3",
        network="newyork16x3",
        roadnet="roadnet_16_3.json",
        sumo_base="newyork_16x3",
        flows=("anon_16_3_newyork_real.json",),
    ),
)


def write_xml(path: Path, root: ET.Element) -> None:
    tree = ET.ElementTree(root)
    if hasattr(ET, "indent"):
        ET.indent(tree, space="\t")
    tree.write(path, encoding="utf-8", xml_declaration=True)


def ensure_repo_root() -> Path:
    repo = Path(__file__).resolve().parents[1]
    if not (repo / "common" / "converter.py").exists():
        raise SystemExit(f"cannot find JL-GAT repo root from {__file__}")
    return repo


def import_converter(repo: Path):
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    from common import converter

    return converter


def convert_cityflow_to_sumo(repo: Path, scenario: Scenario) -> None:
    converter = import_converter(repo)
    common_dir = repo / "common"
    old_cwd = Path.cwd()
    os.chdir(common_dir)
    try:
        rel_dir = Path(scenario.name)
        roadnet_rel = rel_dir / scenario.roadnet
        sumo_net_rel = rel_dir / f"{scenario.sumo_base}.net.xml"
        converter.cityflow2sumo_net(
            SimpleNamespace(cityflownet=str(roadnet_rel), or_sumonet=str(sumo_net_rel))
        )

        for flow in scenario.flows:
            flow_rel = rel_dir / flow
            route_rel = rel_dir / f"{Path(flow).stem}.rou.xml"
            converter.cityflow2sumo_flow(
                SimpleNamespace(cityflowtraffic=str(flow_rel), or_sumotraffic=str(route_rel))
            )
    finally:
        os.chdir(old_cwd)


def four_phase_roadnet_name(scenario: Scenario) -> str:
    return f"{Path(scenario.roadnet).stem}_4phase.json"


def write_four_phase_cityflow_roadnet(raw_dir: Path, scenario: Scenario) -> str:
    src_path = raw_dir / scenario.roadnet
    dst_name = four_phase_roadnet_name(scenario)
    dst_path = raw_dir / dst_name
    roadnet = json.loads(src_path.read_text())

    phases = (
        lambda road_link: road_link.get("type") == "go_straight"
        and road_link.get("startRoad", "").rsplit("_", 1)[-1] in {"1", "3"},
        lambda road_link: road_link.get("type") == "turn_left"
        and road_link.get("startRoad", "").rsplit("_", 1)[-1] in {"1", "3"},
        lambda road_link: road_link.get("type") == "go_straight"
        and road_link.get("startRoad", "").rsplit("_", 1)[-1] in {"0", "2"},
        lambda road_link: road_link.get("type") == "turn_left"
        and road_link.get("startRoad", "").rsplit("_", 1)[-1] in {"0", "2"},
    )

    for intersection in roadnet["intersections"]:
        road_links = intersection.get("roadLinks", [])
        lightphases = [{"time": 5, "availableRoadLinks": []}]
        for selector in phases:
            lightphases.append(
                {
                    "time": 30,
                    "availableRoadLinks": [
                        idx for idx, road_link in enumerate(road_links) if selector(road_link)
                    ],
                }
            )
        intersection.setdefault("trafficLight", {})["lightphases"] = lightphases

    dst_path.write_text(json.dumps(roadnet, indent=2) + "\n")
    return dst_name


def add_sidewalks(edge_path: Path, ped_edge_path: Path, width: str) -> None:
    tree = ET.parse(edge_path)
    root = tree.getroot()
    for edge in root.findall("edge"):
        edge.set("sidewalkWidth", width)
    write_xml(ped_edge_path, root)


def shift_connection_lanes(con_path: Path, ped_con_path: Path) -> None:
    tree = ET.parse(con_path)
    root = tree.getroot()
    for con in root.findall("connection"):
        for attr in ("fromLane", "toLane"):
            if attr in con.attrib:
                con.set(attr, str(int(con.attrib[attr]) + 1))
    write_xml(ped_con_path, root)


def run_netconvert(raw_dir: Path, scenario: Scenario) -> None:
    base = raw_dir / scenario.sumo_base
    cmd = [
        "netconvert",
        f"--node-files={base}.nod.xml",
        f"--edge-files={base}_ped.edg.xml",
        f"--connection-files={base}_ped.con.xml",
        f"--tllogic-files={base}.tll.xml",
        "--crossings.guess=true",
        "--walkingareas=true",
        f"--output-file={base}_ped.net.xml",
    ]
    subprocess.run(cmd, check=True)


def patch_four_phase_tls(net_path: Path) -> None:
    tree = ET.parse(net_path)
    root = tree.getroot()

    vehicle_links: dict[str, list[tuple[int, str, str]]] = {}
    ped_links: dict[str, list[tuple[int, int]]] = {}
    for con in root.findall("connection"):
        tl = con.attrib.get("tl")
        link = con.attrib.get("linkIndex")
        from_edge = con.attrib.get("from", "")
        to_edge = con.attrib.get("to", "")
        if not tl or link is None:
            continue
        link_index = int(link)
        if from_edge.startswith(":") and "_w" in from_edge and to_edge.startswith(":") and "_c" in to_edge:
            crossing_idx = int(to_edge.rsplit("_c", 1)[1])
            ped_links.setdefault(tl, []).append((link_index, crossing_idx))
            continue
        if not from_edge.startswith(":") and not to_edge.startswith(":"):
            vehicle_links.setdefault(tl, []).append(
                (link_index, from_edge, con.attrib.get("dir", ""))
            )

    for tl_logic in root.findall("tlLogic"):
        tl_id = tl_logic.attrib.get("id")
        veh = vehicle_links.get(tl_id)
        if not veh:
            continue
        peds = ped_links.get(tl_id, [])
        max_link = max([idx for idx, _, _ in veh] + [idx for idx, _ in peds])

        phases = [
            ("ns_straight", lambda road, direction: road.rsplit("_", 1)[-1] in {"1", "3"} and direction == "s"),
            ("ns_left", lambda road, direction: road.rsplit("_", 1)[-1] in {"1", "3"} and direction == "l"),
            ("ew_straight", lambda road, direction: road.rsplit("_", 1)[-1] in {"0", "2"} and direction == "s"),
            ("ew_left", lambda road, direction: road.rsplit("_", 1)[-1] in {"0", "2"} and direction == "l"),
        ]

        for old_phase in list(tl_logic.findall("phase")):
            tl_logic.remove(old_phase)

        right_turn_indices = {link_idx for link_idx, _, direction in veh if direction == "r"}
        yellow_state = ["r"] * (max_link + 1)
        for link_idx in right_turn_indices:
            yellow_state[link_idx] = "s"

        for phase_name, selector in phases:
            state = ["r"] * (max_link + 1)
            for link_idx in right_turn_indices:
                state[link_idx] = "s"
            for link_idx, from_road, direction in veh:
                if selector(from_road, direction):
                    state[link_idx] = "G"
            for link_idx, crossing_idx in peds:
                if phase_name == "ns_straight" and crossing_idx in {1, 3}:
                    state[link_idx] = "G"
                elif phase_name == "ew_straight" and crossing_idx in {0, 2}:
                    state[link_idx] = "G"

            ET.SubElement(tl_logic, "phase", {"duration": "30", "state": "".join(state)})
            ET.SubElement(
                tl_logic,
                "phase",
                {"duration": "5", "state": "".join(yellow_state)},
            )

    write_xml(net_path, root)


def validate_four_phase_tls(net_path: Path) -> None:
    root = ET.parse(net_path).getroot()
    right_turn_links: dict[str, set[int]] = {}
    for con in root.findall("connection"):
        tl = con.attrib.get("tl")
        link = con.attrib.get("linkIndex")
        if not tl or link is None:
            continue
        from_edge = con.attrib.get("from", "")
        to_edge = con.attrib.get("to", "")
        if from_edge.startswith(":") or to_edge.startswith(":"):
            continue
        if con.attrib.get("dir") == "r":
            right_turn_links.setdefault(tl, set()).add(int(link))

    bad_tl = []
    for tl_logic in root.findall("tlLogic"):
        tl_id = tl_logic.attrib.get("id")
        phases = tl_logic.findall("phase")
        if not phases:
            continue
        if len(phases) != 8:
            bad_tl.append(f"{tl_id}: {len(phases)} phases")
            continue
        green_phases = phases[0::2]
        if any(not any(ch == "G" for ch in phase.attrib.get("state", "")) for phase in green_phases):
            bad_tl.append(f"{tl_id}: empty green phase")
        for phase_idx, phase in enumerate(phases):
            state = phase.attrib.get("state", "")
            for link_idx in right_turn_links.get(tl_id, set()):
                if link_idx >= len(state) or state[link_idx] != "s":
                    bad_tl.append(f"{tl_id}: right-turn link {link_idx} is not s in phase {phase_idx}")
                    break

    if bad_tl:
        sample = "; ".join(bad_tl[:5])
        raise SystemExit(f"{net_path}: invalid 4-action tlLogic: {sample}")


def validate_pedestrian_net(net_path: Path) -> None:
    root = ET.parse(net_path).getroot()
    ped_lanes = {
        lane.attrib["id"]
        for lane in root.findall(".//lane")
        if lane.attrib.get("allow") == "pedestrian"
    }
    sidewalk_lanes = {
        lane_id
        for lane_id in ped_lanes
        if not lane_id.startswith(":")
    }
    crossing_edges = [
        edge.attrib["id"]
        for edge in root.findall("edge")
        if edge.attrib.get("function") == "crossing"
    ]

    if not sidewalk_lanes:
        raise SystemExit(f"{net_path}: no sidewalk lanes found on normal edges")
    if not crossing_edges:
        raise SystemExit(f"{net_path}: no pedestrian crossing edges found")

    bad = []
    for con in root.findall("connection"):
        from_edge = con.attrib.get("from", "")
        to_edge = con.attrib.get("to", "")
        if from_edge.startswith(":") or to_edge.startswith(":"):
            continue
        from_lane = con.attrib.get("fromLane")
        to_lane = con.attrib.get("toLane")
        if from_lane is None or to_lane is None:
            continue
        from_lane_id = f"{from_edge}_{from_lane}"
        to_lane_id = f"{to_edge}_{to_lane}"
        if from_lane_id in ped_lanes or to_lane_id in ped_lanes:
            bad.append((from_edge, to_edge, from_lane_id, to_lane_id))

    if bad:
        sample = "; ".join(f"{fr}->{to} via {fl}->{tl}" for fr, to, fl, tl in bad[:5])
        raise SystemExit(
            f"{net_path}: {len(bad)} vehicle connections touch pedestrian-only lanes: {sample}"
        )

    validate_four_phase_tls(net_path)


def write_pedestrian_routes(raw_dir: Path, scenario: Scenario, flow_stem: str, period: float) -> Path:
    roadnet = json.loads((raw_dir / scenario.roadnet).read_text())
    route_path = raw_dir / f"pedestrians_{flow_stem}.rou.xml"

    root = ET.Element(
        "routes",
        {
            "xmlns:xsi": "http://www.w3.org/2001/XMLSchema-instance",
            "xsi:noNamespaceSchemaLocation": "http://sumo.dlr.de/xsd/routes_file.xsd",
        },
    )
    ped_dist = ET.SubElement(root, "vTypeDistribution", {"id": "ped_dist"})
    ET.SubElement(
        ped_dist,
        "vType",
        {
            "id": "ped_quick",
            "vClass": "pedestrian",
            "probability": "0.25",
            "actionStepLength": "0.5",
            "speedFactor": "1.10",
            "speedDev": "0.15",
            "impatience": "0.7",
            "color": "1,0.5,0",
        },
    )
    ET.SubElement(
        ped_dist,
        "vType",
        {
            "id": "ped_normal",
            "vClass": "pedestrian",
            "probability": "0.50",
            "actionStepLength": "1.5",
            "speedFactor": "1.00",
            "speedDev": "0.10",
            "impatience": "0.5",
            "color": "0,0.7,1",
        },
    )
    ET.SubElement(
        ped_dist,
        "vType",
        {
            "id": "ped_slow",
            "vClass": "pedestrian",
            "probability": "0.25",
            "actionStepLength": "2.2",
            "speedFactor": "0.85",
            "speedDev": "0.15",
            "impatience": "0.2",
            "color": "0.5,0,0.5",
        },
    )

    seen: set[tuple[str, str]] = set()
    direction_labels = {"3": "ns", "1": "sn", "0": "we", "2": "ew"}
    direction_order = {"ns": 0, "sn": 1, "we": 2, "ew": 3}
    count = 0
    for intersection in roadnet["intersections"]:
        if intersection.get("virtual"):
            continue
        iid = intersection["id"].replace("intersection_", "")
        straight_links = [
            road_link
            for road_link in intersection.get("roadLinks", [])
            if road_link.get("type") == "go_straight"
        ]
        straight_links.sort(
            key=lambda road_link: direction_order.get(
                direction_labels.get(road_link.get("startRoad", "").rsplit("_", 1)[-1], ""),
                99,
            )
        )
        for road_link in straight_links:
            pair = (road_link["startRoad"], road_link["endRoad"])
            if pair in seen:
                continue
            seen.add(pair)
            count += 1
            direction = direction_labels.get(
                road_link.get("startRoad", "").rsplit("_", 1)[-1],
                str(count),
            )
            person = ET.SubElement(
                root,
                "personFlow",
                {
                    "id": f"ped_{iid}_{direction}",
                    "type": "ped_dist",
                    "begin": "0",
                    "end": "3600",
                    "period": f"{period:.1f}",
                },
            )
            ET.SubElement(
                person,
                "walk",
                {"departPos": "last", "from": road_link["startRoad"], "to": road_link["endRoad"]},
            )

    if count == 0:
        raise SystemExit(f"{scenario.name}: no straight roadLinks found for pedestrian routes")
    write_xml(route_path, root)
    return route_path


def write_sumocfg(path: Path, net_file: str, route_files: list[str]) -> None:
    root = ET.Element("configuration")
    input_node = ET.SubElement(root, "input")
    ET.SubElement(input_node, "net-file", {"value": net_file})
    ET.SubElement(input_node, "route-files", {"value": ",".join(route_files)})
    time_node = ET.SubElement(root, "time")
    ET.SubElement(time_node, "begin", {"value": "0"})
    ET.SubElement(time_node, "end", {"value": "3600"})
    write_xml(path, root)


def write_libsignal_cfg(
    cfg_path: Path,
    network: str,
    raw_rel_dir: str,
    roadnet_file: str,
    flow_file: str,
    combined_file: str | None,
    convert_roadnet: str,
    convert_flow: str,
    replay_name: str,
) -> None:
    cfg = {
        "network": network,
        "interval": 1.0,
        "seed": 0,
        "dir": "data/",
        "roadnetFile": f"{raw_rel_dir}/{roadnet_file}",
        "flowFile": f"{raw_rel_dir}/{flow_file}",
        "convertroadnetFile": f"{raw_rel_dir}/{convert_roadnet}",
        "convertflowFile": f"{raw_rel_dir}/{convert_flow}",
        "no_warning": True,
        "name": replay_name,
        "yellow_length": 3,
        "gui": False,
        "roadnetLogFile": f"output_data/tsc/cityflow_presslight/{replay_name}/replay/replay_log.json",
        "replayLogFile": f"output_data/tsc/cityflow_presslight/{replay_name}/replay/replay_log.txt",
    }
    if combined_file is not None:
        cfg["combined_file"] = f"{raw_rel_dir}/{combined_file}"
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n")


def write_cityflow_cfg(
    cfg_path: Path,
    network: str,
    raw_rel_dir: str,
    roadnet: str,
    flow: str,
    replay_name: str,
) -> None:
    cfg = {
        "network": network,
        "interval": 1.0,
        "seed": 0,
        "dir": "data/",
        "roadnetFile": f"{raw_rel_dir}/{roadnet}",
        "flowFile": f"{raw_rel_dir}/{flow}",
        "rlTrafficLight": True,
        "saveReplay": True,
        "roadnetLogFile": f"output_data/tsc/cityflow_presslight/{replay_name}/replay/replay_log.json",
        "replayLogFile": f"output_data/tsc/cityflow_presslight/{replay_name}/replay/replay_log.txt",
    }
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n")


def prepare_scenario(repo: Path, scenario: Scenario, ped_period: float) -> None:
    raw_dir = repo / "data" / "raw_data" / scenario.name
    cfg_dir = repo / "configs" / "sim"
    raw_rel_dir = f"raw_data/{scenario.name}"

    four_phase_roadnet = write_four_phase_cityflow_roadnet(raw_dir, scenario)
    convert_cityflow_to_sumo(repo, scenario)

    base = raw_dir / scenario.sumo_base
    patch_four_phase_tls(Path(f"{base}.net.xml"))
    validate_four_phase_tls(Path(f"{base}.net.xml"))
    add_sidewalks(Path(f"{base}.edg.xml"), Path(f"{base}_ped.edg.xml"), "2.00")
    shift_connection_lanes(Path(f"{base}.con.xml"), Path(f"{base}_ped.con.xml"))
    run_netconvert(raw_dir, scenario)
    patch_four_phase_tls(Path(f"{base}_ped.net.xml"))
    validate_pedestrian_net(Path(f"{base}_ped.net.xml"))

    for flow in scenario.flows:
        flow_stem = Path(flow).stem
        route_name = f"{flow_stem}.rou.xml"
        ped_route = write_pedestrian_routes(raw_dir, scenario, flow_stem, ped_period)

        sumocfg_name = f"{flow_stem}.sumocfg"
        ped_sumocfg_name = f"{flow_stem}_ped.sumocfg"
        write_sumocfg(raw_dir / sumocfg_name, f"{scenario.sumo_base}.net.xml", [route_name])
        write_sumocfg(
            raw_dir / ped_sumocfg_name,
            f"{scenario.sumo_base}_ped.net.xml",
            [route_name, ped_route.name],
        )

        cfg_suffix = flow_stem.replace("anon_", "").replace("_newyork_", "_").replace("_jinan_", "_")
        cityflow_replay = f"cityflow_{scenario.network}_{cfg_suffix}"
        sumo_replay = f"sumo_{scenario.network}_{cfg_suffix}"
        ped_replay = f"{sumo_replay}_ped"

        write_cityflow_cfg(
            cfg_dir / f"cityflow_{scenario.network}_{cfg_suffix}.cfg",
            scenario.network,
            raw_rel_dir,
            four_phase_roadnet,
            flow,
            cityflow_replay,
        )
        write_libsignal_cfg(
            cfg_dir / f"sumo_{scenario.network}_{cfg_suffix}.cfg",
            f"{scenario.network}_sumo",
            raw_rel_dir,
            f"{scenario.sumo_base}.net.xml",
            route_name,
            sumocfg_name,
            four_phase_roadnet,
            flow,
            sumo_replay,
        )
        write_libsignal_cfg(
            cfg_dir / f"sumo_{scenario.network}_{cfg_suffix}_ped.cfg",
            f"{scenario.network}_sumo_ped",
            raw_rel_dir,
            f"{scenario.sumo_base}_ped.net.xml",
            route_name,
            ped_sumocfg_name,
            four_phase_roadnet,
            flow,
            ped_replay,
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--scenario",
        choices=[s.name for s in SCENARIOS] + ["all"],
        default="all",
        help="Scenario to prepare.",
    )
    parser.add_argument(
        "--ped-period",
        type=float,
        default=24.0,
        help="Seconds between generated pedestrian departures per straight crossing.",
    )
    parser.add_argument(
        "--clean-generated",
        action="store_true",
        help="Remove previously generated SUMO XML/routes/configs for selected scenarios before regenerating.",
    )
    args = parser.parse_args()

    repo = ensure_repo_root()
    selected = [s for s in SCENARIOS if args.scenario in ("all", s.name)]

    if args.clean_generated:
        for scenario in selected:
            raw_dir = repo / "data" / "raw_data" / scenario.name
            for pattern in ("*.nod.xml", "*.edg.xml", "*.con.xml", "*.tll.xml", "*.net.xml", "*.rou.xml", "*.sumocfg"):
                for path in raw_dir.glob(pattern):
                    if path.name in {scenario.roadnet, *scenario.flows}:
                        continue
                    path.unlink()
            four_phase_path = raw_dir / four_phase_roadnet_name(scenario)
            if four_phase_path.exists():
                four_phase_path.unlink()
        cfg_dir = repo / "configs" / "sim"
        for scenario in selected:
            for path in cfg_dir.glob(f"*{scenario.network}*.cfg"):
                path.unlink()

    for scenario in selected:
        raw_dir = repo / "data" / "raw_data" / scenario.name
        if not raw_dir.exists():
            raise SystemExit(f"missing copied raw directory: {raw_dir}")
        prepare_scenario(repo, scenario, args.ped_period)

    print("Prepared D2MARL SUMO and pedestrian scenario assets.")


if __name__ == "__main__":
    main()
