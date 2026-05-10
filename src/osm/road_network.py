"""
步骤1: 路网构建与拓扑修复

- 从 OSM GraphML 加载可驾驶路网
- 投影至 UTM 49N 坐标系
- 补充边属性: length, speed, travel_time, bearing
- 剔除异常边和孤立节点
- 建立空间索引 (STRtree) 和 edge_id 映射
- 缓存为 pickle 供后续复用
"""

import logging
import math
import os
import pickle
from typing import Optional

import networkx as nx
import numpy as np
from shapely import STRtree
from shapely.geometry import LineString, Point

from src.io.coords import wgs84_to_utm

logger = logging.getLogger("trajectory_recovery.osm")

# 默认限速表 (km/h)，按 highway 等级分别赋值
DEFAULT_SPEEDS = {
    "motorway": 80,
    "motorway_link": 60,
    "trunk": 80,
    "trunk_link": 60,
    "primary": 60,
    "primary_link": 50,
    "secondary": 50,
    "secondary_link": 40,
    "tertiary": 40,
    "tertiary_link": 30,
    "residential": 30,
    "living_street": 20,
    "unclassified": 30,
    "road": 30,
    "busway": 30,
}

EDGE_ID_ATTR = "__edge_id__"


def _parse_linestring(s: str) -> list[tuple[float, float]]:
    """解析 LINESTRING 字符串为坐标列表 (lon, lat)"""
    s = s.replace("LINESTRING (", "").replace(")", "")
    pts = []
    for p in s.split(","):
        p = p.strip()
        if not p:
            continue
        vals = p.split()
        if len(vals) >= 2:
            pts.append((float(vals[0]), float(vals[1])))
    return pts


def _compute_edge_utm_geometry(u, v, data, G) -> LineString:
    """将边几何转为 UTM LineString，同时计算长度和方位角"""
    if "geometry" in data:
        pts_wgs = _parse_linestring(data["geometry"])
    else:
        lon_u = float(G.nodes[u].get("x", 0))
        lat_u = float(G.nodes[u].get("y", 0))
        lon_v = float(G.nodes[v].get("x", 0))
        lat_v = float(G.nodes[v].get("y", 0))
        pts_wgs = [(lon_u, lat_u), (lon_v, lat_v)]

    utm_pts = [wgs84_to_utm(lon, lat) for lon, lat in pts_wgs]
    return LineString(utm_pts)


def _compute_bearing(line: LineString) -> float:
    """计算 LineString 整体方位角（从起点到终点，0~360度）"""
    coords = list(line.coords)
    if len(coords) < 2:
        return 0.0
    x1, y1 = coords[0]
    x2, y2 = coords[-1]
    angle = math.degrees(math.atan2(x2 - x1, y2 - y1))
    return (angle + 360) % 360


def _get_highway(data: dict) -> str:
    """提取 highway 类型，处理多值情况"""
    hw = data.get("highway", "unclassified")
    if isinstance(hw, list):
        hw = hw[0] if hw else "unclassified"
    return str(hw)


class RoadNetwork:
    """预处理后的西安路网"""

    def __init__(self):
        self.G: nx.MultiDiGraph = None          # networkx 有向图 (UTM坐标)
        self.edge_tree: STRtree = None           # 边几何 STRtree 空间索引
        self.edge_list: list[LineString] = []    # 与 STRtree 对应的边几何列表
        self.edge_tuples: list[tuple] = []       # 与 STRtree 对应的 (u,v,key) 列表
        self.edge_id_map: dict[int, tuple] = {}  # edge_id → (u, v, key)
        self.reverse_map: dict[tuple, int] = {}  # (u, v, key) → edge_id
        self.n_edges: int = 0
        self.n_nodes: int = 0

    # ---- 属性 ----------------------------------------------------------------

    @property
    def T_avg(self) -> float:
        """全网平均通行时间（秒），用于方向惩罚系数计算"""
        if not hasattr(self, "_T_avg"):
            times = []
            for u, v, k, data in self.G.edges(keys=True, data=True):
                tt = data.get("travel_time")
                if tt and tt > 0:
                    times.append(tt)
            self._T_avg = float(np.mean(times)) if times else 10.0
        return self._T_avg

    # ---- 加载 ----------------------------------------------------------------

    def load_from_graphml(self, path: str):
        """从 GraphML 加载路网并预处理"""
        logger.info("Loading OSM graph from %s", path)
        G_raw = nx.read_graphml(path)
        logger.info("Raw graph: %d nodes, %d edges", G_raw.number_of_nodes(), G_raw.number_of_edges())

        # 转为 MultiDiGraph
        G = nx.MultiDiGraph()
        G.graph["crs"] = "EPSG:32649"

        # 处理节点
        for node_id, data in G_raw.nodes(data=True):
            lon = float(data.get("x", 0))
            lat = float(data.get("y", 0))
            if lon == 0 and lat == 0:
                continue
            x, y = wgs84_to_utm(lon, lat)
            G.add_node(node_id, x=x, y=y, lon=lon, lat=lat)

        # 处理边
        edge_id_counter = 0
        edge_geoms = []
        edge_tuples = []
        n_zero_length = 0
        n_no_geom = 0

        for u, v, data in G_raw.edges(data=True):
            # 获取 UTM LineString
            try:
                line = _compute_edge_utm_geometry(u, v, data, G_raw)
            except Exception:
                n_no_geom += 1
                continue

            length = line.length
            if length <= 0:
                n_zero_length += 1
                continue

            hw = _get_highway(data)
            speed_kmh = DEFAULT_SPEEDS.get(hw, 30)
            speed_ms = speed_kmh / 3.6
            travel_time = length / speed_ms
            bearing = _compute_bearing(line)

            # 固定此边的 key
            key = 0
            while G.has_edge(u, v, key):
                key += 1

            G.add_edge(
                u, v, key=key,
                length=length,
                speed_kmh=speed_kmh,
                speed_ms=speed_ms,
                travel_time=travel_time,
                bearing=bearing,
                highway=hw,
                geometry_wkt=line.wkt,
            )

            # 建立 edge_id 映射
            edge_id = edge_id_counter
            G[u][v][key][EDGE_ID_ATTR] = edge_id
            self.edge_id_map[edge_id] = (u, v, key)
            self.reverse_map[(u, v, key)] = edge_id

            edge_geoms.append(line)
            edge_tuples.append((u, v, key))
            edge_id_counter += 1

        # 补充反向边 (步骤1注意事项: 反向边和强连通分量)
        n_rev_added = _add_reverse_edges(G, self, edge_id_counter,
                                         edge_geoms, edge_tuples)
        edge_id_counter += n_rev_added

        self.G = G
        self.n_nodes = G.number_of_nodes()
        self.n_edges = G.number_of_edges()
        self.edge_list = edge_geoms
        self.edge_tuples = edge_tuples

        logger.info("Removed: %d zero-length, %d no-geometry", n_zero_length, n_no_geom)
        logger.info("Reverse edges added: %d", n_rev_added)
        logger.info("Final graph: %d nodes, %d edges", self.n_nodes, self.n_edges)

        # 构建空间索引
        logger.info("Building STRtree spatial index for %d edges...", len(edge_geoms))
        self.edge_tree = STRtree(edge_geoms)
        logger.info("STRtree built")

        # 预计算 T_avg
        _ = self.T_avg
        logger.info("Average travel time: %.2f s", self.T_avg)

    # ---- 缓存 ----------------------------------------------------------------

    def save(self, path: str):
        """保存为 pickle（不含 STRtree，STRtree 不可 pickle）"""
        logger.info("Saving road network to %s", path)
        save_data = {
            "G": self.G,
            "edge_tuples": self.edge_tuples,
            "edge_id_map": self.edge_id_map,
            "reverse_map": self.reverse_map,
            "n_nodes": self.n_nodes,
            "n_edges": self.n_edges,
        }
        with open(path, "wb") as f:
            pickle.dump(save_data, f)
        logger.info("Saved (STRtree will be rebuilt on load)")

    def load(self, path: str):
        """从 pickle 加载路网并重建 STRtree"""
        logger.info("Loading road network from %s", path)
        with open(path, "rb") as f:
            save_data = pickle.load(f)

        self.G = save_data["G"]
        self.edge_tuples = save_data["edge_tuples"]
        self.edge_id_map = save_data["edge_id_map"]
        self.reverse_map = save_data["reverse_map"]
        self.n_nodes = save_data["n_nodes"]
        self.n_edges = save_data["n_edges"]

        # 重建 edge_list 和 STRtree
        self.edge_list = []
        for u, v, key in self.edge_tuples:
            wkt = self.G[u][v][key].get("geometry_wkt", "")
            if wkt:
                self.edge_list.append(LineString(
                    [(float(x), float(y)) for x, y in
                     _parse_wkt_linestring(wkt)]))
            else:
                x_u, y_u = self.G.nodes[u]["x"], self.G.nodes[u]["y"]
                x_v, y_v = self.G.nodes[v]["x"], self.G.nodes[v]["y"]
                self.edge_list.append(LineString([(x_u, y_u), (x_v, y_v)]))

        self.edge_tree = STRtree(self.edge_list)
        logger.info("Road network loaded: %d nodes, %d edges", self.n_nodes, self.n_edges)

    # ---- 查询 ----------------------------------------------------------------

    def get_edge_geometry(self, edge_id: int) -> Optional[LineString]:
        """通过 edge_id 获取边的 UTM LineString"""
        idx = self.edge_id_map.get(edge_id)
        if idx is None:
            return None
        u, v, key = idx
        wkt = self.G[u][v][key].get("geometry_wkt", "")
        if wkt:
            return LineString(_parse_wkt_linestring(wkt))
        x_u, y_u = self.G.nodes[u]["x"], self.G.nodes[u]["y"]
        x_v, y_v = self.G.nodes[v]["x"], self.G.nodes[v]["y"]
        return LineString([(x_u, y_u), (x_v, y_v)])

    def project_point(self, x: float, y: float, edge_id: int) -> dict:
        """将 UTM 点投影到指定边上，返回投影坐标和比例"""
        line = self.get_edge_geometry(edge_id)
        if line is None:
            return None
        point = Point(x, y)
        proj_dist = line.project(point, normalized=True)  # 0~1
        proj_pt = line.interpolate(proj_dist, normalized=True)
        distance = point.distance(proj_pt)
        return {
            "edge_id": edge_id,
            "projected_x": proj_pt.x,
            "projected_y": proj_pt.y,
            "proportion": proj_dist,
            "distance": distance,
        }

    def query_nearby_edges(self, x: float, y: float, radius: float = 35.0) -> list[int]:
        """查询 UTM 点周围指定半径内的所有边，返回 edge_id 列表"""
        point = Point(x, y)
        indices = self.edge_tree.query(point, predicate="dwithin", distance=radius)
        if hasattr(indices, "tolist"):
            indices = indices.tolist()
        elif isinstance(indices, (int, np.integer)):
            indices = [indices]

        edge_ids = []
        for idx in indices:
            u, v, key = self.edge_tuples[idx]
            edge_ids.append(self.G[u][v][key][EDGE_ID_ATTR])
        return edge_ids


def _add_reverse_edges(G, rn, edge_id_counter, edge_geoms, edge_tuples):
    """
    为缺失反向边的路段补充反向边。

    对于非高速路段（motorway/motorway_link 除外），
    若图中有 (u→v) 但无 (v→u)，则创建反向边 (v→u)，
    保持与正向边相同的属性但反转几何。
    这使得 Dijkstra 可以沿两向道路双向行驶，避免绕行。
    """
    # 不需要反向边的高速类型
    NO_REVERSE_TYPES = {"motorway", "motorway_link"}

    # 收集现有边
    edges_to_add = []
    existing_edges = set()
    for u, v, k, data in G.edges(keys=True, data=True):
        existing_edges.add((u, v))

    for u, v, k, data in G.edges(keys=True, data=True):
        hw = data.get("highway", "unknown")
        if hw in NO_REVERSE_TYPES:
            continue
        if (v, u) in existing_edges:
            continue  # 反向边已存在

        # 构造反向边属性
        rev_data = dict(data)
        rev_data["bearing"] = (data.get("bearing", 0) + 180) % 360
        # 反转几何 WKT
        wkt = data.get("geometry_wkt", "")
        if wkt:
            rev_wkt = _reverse_wkt_linestring(wkt)
            rev_data["geometry_wkt"] = rev_wkt

        edges_to_add.append((v, u, rev_data))

    # 批量添加
    for v, u, rev_data in edges_to_add:
        key = 0
        while G.has_edge(v, u, key):
            key += 1
        G.add_edge(v, u, key=key, **rev_data)

        edge_id = edge_id_counter
        G[v][u][key]["__edge_id__"] = edge_id
        rn.edge_id_map[edge_id] = (v, u, key)
        rn.reverse_map[(v, u, key)] = edge_id

        # 重建反向边的 LineString
        wkt = rev_data.get("geometry_wkt", "")
        if wkt:
            line = LineString(_parse_wkt_linestring(wkt))
        else:
            x_u, y_u = G.nodes[u]["x"], G.nodes[u]["y"]
            x_v, y_v = G.nodes[v]["x"], G.nodes[v]["y"]
            line = LineString([(x_v, y_v), (x_u, y_u)])
        edge_geoms.append(line)
        edge_tuples.append((v, u, key))
        edge_id_counter += 1

    return len(edges_to_add)


def _reverse_wkt_linestring(wkt: str) -> str:
    """反转 LINESTRING WKT 字符串的顶点顺序"""
    pts = _parse_wkt_linestring(wkt)
    if not pts:
        return wkt
    rev_pts = list(reversed(pts))
    coords = ", ".join(f"{x} {y}" for x, y in rev_pts)
    return f"LINESTRING ({coords})"


def _parse_wkt_linestring(wkt: str) -> list[tuple[float, float]]:
    """解析 WKT LINESTRING 为 (x,y) 列表"""
    s = wkt.replace("LINESTRING (", "").replace(")", "")
    pts = []
    for p in s.split(","):
        p = p.strip()
        if not p:
            continue
        vals = p.split()
        if len(vals) >= 2:
            pts.append((float(vals[0]), float(vals[1])))
    return pts


def load_or_build(data_path: str, cache_path: str) -> RoadNetwork:
    """加载缓存或从头构建路网"""
    rn = RoadNetwork()
    if os.path.exists(cache_path):
        try:
            rn.load(cache_path)
            return rn
        except Exception:
            logger.warning("Failed to load cache, rebuilding")
    rn.load_from_graphml(data_path)
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    rn.save(cache_path)
    return rn
