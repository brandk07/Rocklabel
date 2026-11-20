"""Build the Foxglove layout for ``lance-replay``: the Lance team's own layout
with a ROCK MODEL tab added in front.

Foxglove cannot be told to load a layout file from outside, so this writes
``foxglove-layout.json`` beside this module and the user imports it once
(Layouts -> Import from file). Every topic it names is fixed (m1..m4), so the
same import works for any models picked on the dashboard; the file is only
rebuilt when the Lance layout or this module changes.

The ROCK MODEL tab holds four sub-tabs, each with the same control column
(pause, speed, the model's live settings):

  Replay   height and model m1's confidence side by side, cameras in step
  Compare  m1..m4 in a 2 x 2 grid, cameras in step
  Overlay  every model's rock outlines on one height map, in its own colour
  Stats    the node's readouts and per-model plots over time

Plain Python (no ROS); run it directly to rebuild by hand.
"""

from __future__ import annotations

import copy
import itertools
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "foxglove-layout.json")
MAX_SLOTS = 4
#: Matches model_node.SLOT_RGB: orange, cyan, lime, magenta.
SLOT_HEX = ["#ff7300", "#1accff", "#8cff33", "#ff4de6"]
SPEEDS = (0.25, 0.5, 1, 2, 4)
#: Where the competition arena sits in odom; the cameras start looking at it.
ARENA_CENTRE = [-2.5, -1.5, 0.0]

_ids = itertools.count()


def _id(kind: str) -> str:
    return f"{kind}!rm{next(_ids)}"


def lance_layout_path(ros_ws: str | None = None) -> str | None:
    ws = ros_ws or os.environ.get("LANCE_WS") or os.path.expanduser("~/Documents/lanceDataSim")
    for rel in ("src/foxglove_layout.json", "lance-2026/foxglove_layout.json"):
        p = os.path.join(ws, rel)
        if os.path.isfile(p):
            return p
    return None


# --------------------------------------------------------------------------- #
# Panels
# --------------------------------------------------------------------------- #
def split(direction: str, first, second, pct: float | None = None) -> dict:
    node = {"first": first, "second": second, "direction": direction}
    if pct is not None:
        node["splitPercentage"] = pct
    return node


def chain(direction: str, items: list, pcts: list[float] | None = None):
    """Nest ``items`` into binary splits; ``pcts`` are each item's share in %."""
    if len(items) == 1:
        return items[0]
    shares = pcts or [100 / len(items)] * len(items)
    first = shares[0] / sum(shares) * 100
    return split(direction, items[0], chain(direction, items[1:], shares[1:]), first)


def call_service(cfg: dict, service: str, payload: dict, text: str, color: str,
                 title: str) -> str:
    pid = _id("CallService")
    cfg[pid] = {"requestPayload": json.dumps(payload, indent=2), "layout": "vertical",
                "timeoutSeconds": 10, "serviceName": service, "editingMode": False,
                "buttonText": text, "buttonColor": color, "foxglovePanelTitle": title}
    return pid


def controls(cfg: dict) -> dict:
    """Pause / speed buttons, the model's live settings, and its readouts."""
    pause = call_service(cfg, "/rosbag2_player/toggle_paused", {}, "Pause / resume",
                         "#5500ff", "Playback")
    speeds = [call_service(cfg, "/rosbag2_player/set_rate", {"rate": float(s)},
                           f"{s:g}x", "#1a6dff", f"{s:g}x") for s in SPEEDS]
    params = _id("Parameters")
    cfg[params] = {"title": "Model settings", "foxglovePanelTitle": "Model settings"}
    diag = _id("DiagnosticSummary")
    cfg[diag] = {"minLevel": 0, "pinnedIds": [], "hardwareIdFilter": "",
                 "topicToRender": "/rock_model/stats", "sortByLevel": False,
                 "foxglovePanelTitle": "Readouts"}
    return chain("column", [pause, chain("row", speeds), params, diag], [10, 10, 45, 35])


def topics_for(view: str, slot: int = 1, all_slots: bool = False) -> dict:
    """3D topic settings for one view of the map."""
    m = f"/rock_model/m{slot}"
    t = {
        "/robot_description": {"visible": True, "displayMode": "collision",
                               "fallbackColor": "#5a5b5c", "opacity": 0.75},
        "/cardinal_perception/map_cloud": {"visible": False, "colorMode": "flat",
                                           "flatColor": "#8c8c8cff", "pointSize": 1.5},
    }
    cells = {"pointSize": 4, "pointShape": "square", "colorMode": "colormap",
             "colorMap": "turbo", "decayTime": 0}
    if view == "height":
        t[f"{m}/cells"] = {**cells, "visible": True, "colorField": "height",
                           "minValue": -0.05, "maxValue": 0.30}
    else:
        t[f"{m}/cells"] = {**cells, "visible": True, "colorField": "prob",
                           "minValue": 0.0, "maxValue": 1.0}
    slots = range(1, MAX_SLOTS + 1) if all_slots else [slot]
    for s in slots:
        ms = f"/rock_model/m{s}"
        t[f"{ms}/outlines"] = {"visible": view != "height" or all_slots, "showOutlines": True,
                               "namespaces": {"outline": {"visible": True},
                                              "confidence": {"visible": not all_slots},
                                              "name": {"visible": True}}}
        t[f"{ms}/rocks"] = {"visible": False, "colorMode": "flat",
                            "flatColor": SLOT_HEX[s - 1] + "ff", "pointSize": 5}
        t[f"{ms}/grid"] = {"visible": False}
    return t


def view3d(cfg: dict, base: dict, title: str, topics: dict) -> str:
    pid = _id("3D")
    c = copy.deepcopy(base)
    c.update({
        "cameraState": {"perspective": True, "distance": 11, "phi": 35, "thetaOffset": -90,
                        "targetOffset": ARENA_CENTRE, "target": [0, 0, 0],
                        "targetOrientation": [0, 0, 0, 1], "fovy": 45, "near": 0.05,
                        "far": 5000},
        "followMode": "follow-pose", "followTf": "odom", "topics": topics,
        "foxglovePanelTitle": title,
    })
    c.setdefault("scene", {})
    c["scene"] = {**c["scene"], "syncCamera": True, "enableStats": False,
                  "transforms": {"visible": False, "showLabel": False}}
    c.pop("fixedFrame", None)
    cfg[pid] = c
    return pid


def plot(cfg: dict, title: str, index: int) -> str:
    pid = _id("Plot")
    cfg[pid] = {
        "paths": [{"value": f"/rock_model/m{s}/summary.data[{index}]", "enabled": True,
                   "timestampMethod": "receiveTime", "label": f"m{s}",
                   "color": SLOT_HEX[s - 1]} for s in range(1, MAX_SLOTS + 1)],
        "showXAxisLabels": True, "showYAxisLabels": True, "showLegend": True,
        "legendDisplay": "floating", "showPlotValuesInLegend": True, "isSynced": True,
        "xAxisVal": "timestamp", "sidebarDimension": 240, "foxglovePanelTitle": title,
    }
    return pid


DEFAULT_3D = {"followMode": "follow-pose", "scene": {}, "transforms": {}, "layers": {
    "grid": {"visible": True, "drawBehind": False, "frameLocked": True, "label": "Grid",
             "instanceId": "rock-model-grid", "layerId": "foxglove.Grid", "size": 10,
             "divisions": 10, "lineWidth": 1, "color": "#248eff", "position": [0, 0, 0],
             "rotation": [0, 0, 0], "frameId": "odom"}},
    "publish": {"type": "point", "poseTopic": "/move_base_simple/goal",
                "pointTopic": "/clicked_point", "poseEstimateTopic": "/initialpose",
                "poseEstimateXDeviation": 0.5, "poseEstimateYDeviation": 0.5,
                "poseEstimateThetaDeviation": 0.26179939},
    "imageMode": {}, "synchronize": False}


def rock_model_tab(cfg: dict, base3d: dict) -> str:
    """Add the ROCK MODEL panels to ``cfg``; returns the tab panel's id."""
    side = 20
    replay = split("row", controls(cfg), split(
        "row",
        view3d(cfg, base3d, "Height (above floor)", topics_for("height")),
        view3d(cfg, base3d, "m1 confidence + rocks", topics_for("prob", 1))), side)
    grid = [view3d(cfg, base3d, f"m{s} confidence + rocks", topics_for("prob", s))
            for s in range(1, MAX_SLOTS + 1)]
    compare = split("row", controls(cfg), split(
        "column",
        split("column", split("row", grid[0], grid[1]), split("row", grid[2], grid[3])),
        plot(cfg, "Rocks found, per model", 0), 80), side)
    overlay = split("row", controls(cfg), view3d(
        cfg, base3d, "All models' rocks on the height map",
        topics_for("height", 1, all_slots=True)), side)
    detail = _id("DiagnosticStatusPanel")
    cfg[detail] = {"topicToRender": "/rock_model/stats", "selectedHardwareId": "m1",
                   "selectedName": "rock_model: m1", "splitFraction": 0.5,
                   "foxglovePanelTitle": "Readout detail"}
    stats = split("row", controls(cfg), split(
        "row", detail,
        chain("column", [plot(cfg, "Rocks found", 0), plot(cfg, "Detections (cells)", 1),
                         plot(cfg, "Highest confidence", 2), plot(cfg, "Model time (ms)", 3)]),
        35), side)
    tab = _id("Tab")
    cfg[tab] = {"activeTabIdx": 0, "tabs": [
        {"title": "Replay", "layout": replay},
        {"title": "Compare", "layout": compare},
        {"title": "Overlay", "layout": overlay},
        {"title": "Stats", "layout": stats},
    ]}
    return tab


def build(lance_path: str | None) -> dict:
    if lance_path:
        with open(lance_path) as f:
            layout = json.load(f)
    else:
        layout = {"configById": {}, "globalVariables": {}, "userNodes": {},
                  "playbackConfig": {"speed": 1}, "layout": None}
    cfg = layout["configById"]
    base3d = next((v for k, v in cfg.items() if k.startswith("3D!") and "layers" in v),
                  DEFAULT_3D)
    base3d = {k: v for k, v in base3d.items() if k not in ("topics", "cameraState")}
    tab = rock_model_tab(cfg, base3d)
    root = layout.get("layout")
    if isinstance(root, str) and root.startswith("Tab!") and "tabs" in cfg.get(root, {}):
        # The Lance layout is one tab strip: put ROCK MODEL first and open it.
        cfg[root]["tabs"].insert(0, {"title": "ROCK MODEL", "layout": tab})
        cfg[root]["activeTabIdx"] = 0
    elif root is None:
        layout["layout"] = tab
    else:
        top = _id("Tab")
        cfg[top] = {"activeTabIdx": 0, "tabs": [{"title": "ROCK MODEL", "layout": tab},
                                                {"title": "LANCE", "layout": root}]}
        layout["layout"] = top
    return layout


def ensure_layout(ros_ws: str | None = None, out: str = OUT) -> str:
    """Write the layout if it is missing or older than its sources; its path."""
    src = lance_layout_path(ros_ws)
    sources = [__file__] + ([src] if src else [])
    if not os.path.exists(out) or any(os.path.getmtime(s) > os.path.getmtime(out)
                                      for s in sources):
        layout = build(src)
        tmp = out + ".tmp"
        with open(tmp, "w") as f:
            json.dump(layout, f, indent=1)
        os.replace(tmp, out)
    return out


if __name__ == "__main__":
    import sys
    print(ensure_layout(sys.argv[1] if len(sys.argv) > 1 else None))
