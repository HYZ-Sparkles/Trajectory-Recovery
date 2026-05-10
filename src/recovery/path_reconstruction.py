"""
步骤4: 缺失段路径重建

对每个缺失段:
4.1 确定锚点 A, B
4.2 准静止检测 (直线距离<15m 且 时长>30s)
4.3 路径类型判断: 同路段 → 直接跳转; 不同路段 → 确定搜索起止节点
4.4 定义综合成本权重 (travel_time + direction_penalty + turn_penalty)
4.5 Dijkstra 最短路径搜索
4.6 生成路段序列 (含起止比例)
4.7 后备方案 (样条插值 + 最近邻投影)
"""

import logging
from typing import Optional

import networkx as nx
import numpy as np
from scipy.interpolate import CubicSpline

from src.io.coords import utm_to_wgs84, wgs84_to_utm
from src.osm.road_network import RoadNetwork

logger = logging.getLogger("trajectory_recovery.path")


class PathConfig:
    """路径重建参数"""
    stationary_distance: float = 15.0     # 准静止判定距离 (m)
    stationary_duration: float = 30.0     # 准静止判定时长 (s)
    alpha: float = 0.4                    # 方向惩罚系数
    turn_penalty: float = 5.0             # 转弯惩罚 (s)
    tie_breaker_threshold: float = 10.0   # 起止节点判断阈值 (m)
    long_segment_threshold: float = 99999.0 # 长段中点约束阈值 (m, 默认关闭)


def _bearing(x1, y1, x2, y2):
    """计算从 (x1,y1) 到 (x2,y2) 的方位角 (0~360度)"""
    return (np.degrees(np.arctan2(x2 - x1, y2 - y1)) + 360) % 360


def reconstruct_path(
    A: dict, B: dict, rn: RoadNetwork, config: Optional[PathConfig] = None
) -> list[dict]:
    """
    重建缺失段路径，返回路段序列。

    A, B 格式: {timestamp, edge_id, projected_x, projected_y, proportion, confidence}
    返回: [{edge_id, start_prop, end_prop, direction, length, effective_length, geometry_wkt}, ...]
    """
    cfg = config or PathConfig()
    G = rn.G

    # 4.1 锚点已由调用方传入（A, B）
    ax, ay = A["projected_x"], A["projected_y"]
    bx, by = B["projected_x"], B["projected_y"]
    straight_dist = np.sqrt((bx - ax) ** 2 + (by - ay) ** 2)
    T = B["timestamp"] - A["timestamp"]

    # 4.2 准静止检测
    if straight_dist < cfg.stationary_distance and T > cfg.stationary_duration:
        logger.debug("Quasi-stationary: dist=%.1fm, duration=%.0fs", straight_dist, T)
        return _stationary_segment(A, B, rn)

    # 4.3 同路段判断
    if A["edge_id"] == B["edge_id"]:
        logger.debug("Same edge: %d, props %.3f -> %.3f", A["edge_id"], A["proportion"], B["proportion"])
        return _same_edge_segment(A, B, rn)

    # 4.3 不同路段: 确定搜索起止节点
    start_node = _pick_start_node(A, B, rn, cfg)
    end_node = _pick_end_node(A, B, rn, cfg)
    logger.debug("Different edges: start=%s, end=%s", start_node, end_node)

    # 若起止节点相同 → 无需 Dijkstra，直接拼接 A边 + B边
    if start_node == end_node:
        return _direct_connection(A, B, start_node, rn)

    # 4.4 + 4.5 Dijkstra 最短路径（综合成本权重）
    target_bearing = _bearing(ax, ay, bx, by)

    # 长段: 用直线中点做路径约束点，分两段Dijkstra
    if straight_dist > cfg.long_segment_threshold:
        mx, my = (ax + bx) / 2, (ay + by) / 2
        mid_node = _snap_to_nearest_node(rn, mx, my)
        if mid_node is not None and mid_node != start_node and mid_node != end_node:
            try:
                # 第一段: A → midpoint
                pn1, pe1 = _dijkstra_with_cost(G, start_node, mid_node, target_bearing, rn.T_avg, cfg)
                # 第二段: midpoint → B
                pn2, pe2 = _dijkstra_with_cost(G, mid_node, end_node, target_bearing, rn.T_avg, cfg)
                # 合并 (去掉重复的mid_node)
                path_nodes = pn1 + pn2[1:]
                path_edges = pe1 + pe2
                return _build_segment_sequence(path_nodes, path_edges, A, B, rn)
            except (nx.NetworkXNoPath, nx.NodeNotFound):
                pass  # 回退到不分段

    try:
        path_nodes, path_edges = _dijkstra_with_cost(
            G, start_node, end_node, target_bearing, rn.T_avg, cfg
        )
    except (nx.NetworkXNoPath, nx.NodeNotFound):
        logger.warning("Dijkstra failed from %s to %s, using fallback", start_node, end_node)
        return _fallback_spline(A, B, rn)

    # 4.6 生成路段序列
    return _build_segment_sequence(path_nodes, path_edges, A, B, rn)


def _direct_connection(A, B, shared_node, rn):
    """起止节点相同: 直接从 A沿A边→共享节点→沿B边→B"""
    segments = []

    # A 所在边: A.proportion → shared_node
    a_eid = A["edge_id"]
    ua, va, _ = rn.edge_id_map[a_eid]
    line_a = rn.get_edge_geometry(a_eid)
    len_a = line_a.length if line_a else 1.0
    if shared_node == ua:
        a_dir, a_end = -1, 0.0
    elif shared_node == va:
        a_dir, a_end = 1, 1.0
    else:
        a_dir, a_end = 1, 1.0
    segments.append({
        "edge_id": a_eid,
        "start_prop": A["proportion"],
        "end_prop": a_end,
        "direction": a_dir,
        "length": len_a,
        "effective_length": len_a * abs(a_end - A["proportion"]),
        "geometry_wkt": line_a.wkt if line_a else "",
    })

    # B 所在边: shared_node → B.proportion
    b_eid = B["edge_id"]
    ub, vb, _ = rn.edge_id_map[b_eid]
    line_b = rn.get_edge_geometry(b_eid)
    len_b = line_b.length if line_b else 1.0
    if shared_node == ub:
        b_dir, b_start = 1, 0.0
    elif shared_node == vb:
        b_dir, b_start = -1, 1.0
    else:
        b_dir, b_start = 1, 0.0
    segments.append({
        "edge_id": b_eid,
        "start_prop": b_start,
        "end_prop": B["proportion"],
        "direction": b_dir,
        "length": len_b,
        "effective_length": len_b * abs(B["proportion"] - b_start),
        "geometry_wkt": line_b.wkt if line_b else "",
    })

    return segments


# ---- 4.2 准静止 --------------------------------------------------------------

def _stationary_segment(A: dict, B: dict, rn: RoadNetwork) -> list[dict]:
    """准静止: 所有缺失点取 A 的投影坐标（加微量抖动）"""
    eid = A["edge_id"]
    line = rn.get_edge_geometry(eid)
    length = line.length if line else 1.0
    return [{
        "edge_id": eid,
        "start_prop": A["proportion"],
        "end_prop": A["proportion"],
        "direction": 1,
        "length": length,
        "effective_length": 0.0,
        "geometry_wkt": line.wkt if line else "",
    }]


# ---- 4.3 同路段 ---------------------------------------------------------------

def _same_edge_segment(A: dict, B: dict, rn: RoadNetwork) -> list[dict]:
    """同路段: 直接生成单路段序列"""
    eid = A["edge_id"]
    pa, pb = A["proportion"], B["proportion"]
    direction = 1 if pb >= pa else -1
    line = rn.get_edge_geometry(eid)
    length = line.length if line else 1.0
    eff_len = length * abs(pb - pa)
    return [{
        "edge_id": eid,
        "start_prop": pa,
        "end_prop": pb,
        "direction": direction,
        "length": length,
        "effective_length": eff_len,
        "geometry_wkt": line.wkt if line else "",
    }]


# ---- 4.3 搜索起止节点 ---------------------------------------------------------

def _pick_start_node(A: dict, B: dict, rn: RoadNetwork, cfg: PathConfig):
    """选择 A 所在边的较近端点作为搜索起点"""
    ua, va, _ = rn.edge_id_map[A["edge_id"]]
    bx, by = B["projected_x"], B["projected_y"]
    du = np.sqrt((rn.G.nodes[ua]["x"] - bx) ** 2 + (rn.G.nodes[ua]["y"] - by) ** 2)
    dv = np.sqrt((rn.G.nodes[va]["x"] - bx) ** 2 + (rn.G.nodes[va]["y"] - by) ** 2)
    if abs(du - dv) < cfg.tie_breaker_threshold:
        # 用 A 点沿边比例辅助判断: 比例<0.5 则更靠近 ua
        return ua if A["proportion"] < 0.5 else va
    return ua if du <= dv else va


def _pick_end_node(A: dict, B: dict, rn: RoadNetwork, cfg: PathConfig):
    """选择 B 所在边的较近端点作为搜索终点"""
    ub, vb, _ = rn.edge_id_map[B["edge_id"]]
    ax, ay = A["projected_x"], A["projected_y"]
    du = np.sqrt((rn.G.nodes[ub]["x"] - ax) ** 2 + (rn.G.nodes[ub]["y"] - ay) ** 2)
    dv = np.sqrt((rn.G.nodes[vb]["x"] - ax) ** 2 + (rn.G.nodes[vb]["y"] - ay) ** 2)
    if abs(du - dv) < cfg.tie_breaker_threshold:
        return ub if B["proportion"] < 0.5 else vb
    return ub if du <= dv else vb


def _snap_to_nearest_node(rn, x, y):
    """将UTM点投影到最近的路网节点"""
    best_node = None
    best_dist = float("inf")
    for node_id, data in rn.G.nodes(data=True):
        d = np.sqrt((data["x"] - x) ** 2 + (data["y"] - y) ** 2)
        if d < best_dist:
            best_dist = d
            best_node = node_id
    return best_node


# ---- 4.4 + 4.5 Dijkstra -----------------------------------------------------

def _dijkstra_with_cost(G, start_node, end_node, target_bearing, T_avg, cfg: PathConfig):
    """
    以综合成本为权重执行 Dijkstra。

    综合成本 = travel_time + direction_penalty + turn_penalty
      - 基本成本 = travel_time (已在步骤1预计算)
      - 方向惩罚 = α × T_avg × (1 − cos(路段方位角 − 目标方位角))
      - 转弯惩罚 = 5s (仅在相邻边衔接处)

    返回 (path_nodes, path_edges)
    """
    import heapq

    dist = {start_node: 0.0}
    prev_node = {start_node: None}
    prev_edge = {start_node: None}
    pq = [(0.0, start_node, None)]  # (cost, node, incoming_edge_id)

    while pq:
        cost, node, in_edge = heapq.heappop(pq)
        if cost > dist.get(node, float("inf")):
            continue
        if node == end_node:
            break

        for _, neighbor, key, data in G.out_edges(node, keys=True, data=True):
            edge_id = data.get("__edge_id__")
            travel_time = data.get("travel_time", 10.0)
            bearing = data.get("bearing", 0.0)

            # 方向惩罚
            delta_angle = abs(bearing - target_bearing)
            if delta_angle > 180:
                delta_angle = 360 - delta_angle
            dir_penalty = cfg.alpha * T_avg * (1 - np.cos(np.radians(delta_angle)))

            # 转弯惩罚（进入新边时）
            turn = 0.0
            if edge_id is not None and in_edge is not None and edge_id != in_edge:
                turn = cfg.turn_penalty

            new_cost = cost + travel_time + dir_penalty + turn

            if new_cost < dist.get(neighbor, float("inf")):
                dist[neighbor] = new_cost
                prev_node[neighbor] = node
                prev_edge[neighbor] = edge_id
                heapq.heappush(pq, (new_cost, neighbor, edge_id))

    if end_node not in prev_node or prev_node[end_node] is None:
        raise nx.NetworkXNoPath(f"No path from {start_node} to {end_node}")

    # 回溯
    path_nodes = []
    path_edges = []
    cur = end_node
    while cur is not None:
        path_nodes.append(cur)
        prev_n = prev_node[cur]
        if prev_n is not None:
            path_edges.append((prev_n, cur, prev_edge[cur]))
        cur = prev_n
    path_nodes.reverse()
    path_edges.reverse()
    return path_nodes, path_edges


# ---- 4.6 路段序列生成 ---------------------------------------------------------

def _build_segment_sequence(path_nodes, path_edges, A, B, rn):
    """
    将节点序列和边序列还原为有序路段列表。
    路径: A → start_node → [Dijkstra路径] → end_node → B

    path_nodes[0] = start_node (A所在边的一个端点)
    path_nodes[-1] = end_node (B所在边的一个端点)
    path_edges[i] = (u, v, edge_id)
    """
    G = rn.G
    segments = []
    start_node = path_nodes[0]
    end_node = path_nodes[-1]

    def _get_edge_nodes(eid):
        return rn.edge_id_map.get(eid, (None, None, None))

    # ---- 首路段: A 所在边，从 A.proportion → start_node ----
    a_edge_id = A["edge_id"]
    ua, va, _ = _get_edge_nodes(a_edge_id)
    line_a = rn.get_edge_geometry(a_edge_id)
    len_a = line_a.length if line_a else 1.0

    if start_node == ua:
        first_dir, first_end = -1, 0.0
    elif start_node == va:
        first_dir, first_end = 1, 1.0
    else:
        logger.warning("start_node %s not on A's edge %d", start_node, a_edge_id)
        return _same_edge_segment(A, B, rn)

    eff_a = len_a * abs(first_end - A["proportion"])
    segments.append({
        "edge_id": a_edge_id,
        "start_prop": A["proportion"],
        "end_prop": first_end,
        "direction": first_dir,
        "length": len_a,
        "effective_length": eff_a,
        "geometry_wkt": line_a.wkt if line_a else "",
    })

    # ---- 中段: Dijkstra 路径（使用存储的 edge_id）----
    b_edge_covered = False
    for u, v, eid in path_edges:
        if b_edge_covered:
            break
        if eid is None:
            continue

        data = G[u][v].get(rn.reverse_map.get((u, v, eid), 0))
        if data is None:
            # 通过 edge_id 反查 key
            uu, vv, kk = _get_edge_nodes(eid)
            data = G[uu][vv][kk] if kk is not None else None
            if data is None:
                continue

        line = rn.get_edge_geometry(eid)
        length = data.get("length", line.length if line else 1.0)

        if eid == B["edge_id"]:
            b_edge_covered = True
            ub, vb, _ = _get_edge_nodes(B["edge_id"])
            if u == ub:
                direction, start_p, end_p = 1, 0.0, B["proportion"]
            elif u == vb:
                direction, start_p, end_p = -1, 1.0, B["proportion"]
            elif v == ub:
                direction, start_p, end_p = -1, 1.0, B["proportion"]
            elif v == vb:
                direction, start_p, end_p = 1, 0.0, B["proportion"]
            else:
                direction, start_p, end_p = 1, 0.0, 1.0
                b_edge_covered = False
        else:
            direction, start_p, end_p = 1, 0.0, 1.0

        eff_len = length * abs(end_p - start_p)
        segments.append({
            "edge_id": eid,
            "start_prop": start_p,
            "end_prop": end_p,
            "direction": direction,
            "length": length,
            "effective_length": eff_len,
            "geometry_wkt": line.wkt if line else "",
        })

    # ---- 末段: 若 B 所在边未被 Dijkstra 覆盖，从 end_node 追加到 B ----
    if not b_edge_covered:
        b_edge_id = B["edge_id"]
        ub, vb, _ = _get_edge_nodes(b_edge_id)
        line_b = rn.get_edge_geometry(b_edge_id)
        len_b = line_b.length if line_b else 1.0

        if end_node == ub:
            b_dir, b_start = 1, 0.0
        elif end_node == vb:
            b_dir, b_start = -1, 1.0
        else:
            du = np.sqrt((rn.G.nodes[ub]["x"] - rn.G.nodes[end_node]["x"]) ** 2 +
                        (rn.G.nodes[ub]["y"] - rn.G.nodes[end_node]["y"]) ** 2)
            dv = np.sqrt((rn.G.nodes[vb]["x"] - rn.G.nodes[end_node]["x"]) ** 2 +
                        (rn.G.nodes[vb]["y"] - rn.G.nodes[end_node]["y"]) ** 2)
            b_dir, b_start = (1, 0.0) if du <= dv else (-1, 1.0)

        eff_b = len_b * abs(B["proportion"] - b_start)
        segments.append({
            "edge_id": b_edge_id,
            "start_prop": b_start,
            "end_prop": B["proportion"],
            "direction": b_dir,
            "length": len_b,
            "effective_length": eff_b,
            "geometry_wkt": line_b.wkt if line_b else "",
        })

    return segments


def _best_edge_key(G, u, v):
    """找两点间 travel_time 最小的边的 key"""
    best_key, best_tt = None, float("inf")
    for k, data in G[u][v].items():
        tt = data.get("travel_time", 10)
        if tt < best_tt:
            best_tt, best_key = tt, k
    return best_key


# ---- 4.7 后备方案 -------------------------------------------------------------

def _fallback_spline(A: dict, B: dict, rn: RoadNetwork) -> list[dict]:
    """三次样条插值 + 最近邻投影到路网"""
    # 生成 A→B 的直线插值点
    n_pts = 10
    ts = np.linspace(0, 1, n_pts)
    xs = np.array([A["projected_x"], B["projected_x"]])
    ys = np.array([A["projected_y"], B["projected_y"]])
    t_vals = np.array([0, 1])

    cs_x = CubicSpline(t_vals, xs, bc_type="natural")
    cs_y = CubicSpline(t_vals, ys, bc_type="natural")

    interp_x = cs_x(ts)
    interp_y = cs_y(ts)

    # 每个插值点投影到最近路段
    segments = []
    from shapely.geometry import Point

    for px, py in zip(interp_x, interp_y):
        idx = rn.edge_tree.nearest(Point(px, py))
        u, v, key = rn.edge_tuples[idx]
        eid = rn.G[u][v][key]["__edge_id__"]
        proj = rn.project_point(px, py, eid)
        if proj:
            line = rn.get_edge_geometry(eid)
            segments.append({
                "edge_id": eid,
                "start_prop": proj["proportion"],
                "end_prop": proj["proportion"],
                "direction": 1,
                "length": line.length if line else 10.0,
                "effective_length": 0.0,
                "geometry_wkt": line.wkt if line else "",
            })

    # 合并连续的重复路段
    merged = []
    for seg in segments:
        if merged and seg["edge_id"] == merged[-1]["edge_id"]:
            merged[-1]["end_prop"] = seg["end_prop"]
            merged[-1]["effective_length"] = (
                merged[-1]["length"] * abs(merged[-1]["end_prop"] - merged[-1]["start_prop"])
            )
        else:
            merged.append(seg)

    logger.warning("Fallback spline used: %d segments", len(merged))
    return merged if merged else _same_edge_segment(A, B, rn)
