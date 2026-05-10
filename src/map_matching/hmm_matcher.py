"""
步骤3: 已知点地图匹配

采用隐马尔可夫模型（HMM）对每条轨迹的已知点序列进行地图匹配：
- 观测概率: 高斯分布，σ = 5~8m
- 转移概率: 路径一致性 + 时间一致性 联合
- Viterbi 解码 + 失败回退 (最近邻投影)
"""

import logging
from functools import lru_cache
from typing import Optional

import networkx as nx
import numpy as np
from shapely.geometry import Point

from src.io.coords import batch_wgs84_to_utm
from src.osm.road_network import RoadNetwork

logger = logging.getLogger("trajectory_recovery.hmm")

# 数值稳定常量
LOG_ZERO = -1e9
_MIN_PROB = 1e-100


class HMMConfig:
    """HMM 匹配参数（数据探索后修正）"""
    sigma: float = 6.0            # 观测概率标准差 (m)
    candidate_radius: float = 40.0  # 候选搜索半径 (m)
    max_candidates: int = 8       # 每个点最多候选数
    lambda_route: float = 2.0     # 路径一致性衰减系数
    v_max_ms: float = 22.0        # 速度合理性上限 (m/s, ≈80 km/h)
    v_scale_ms: float = 2.8       # 速度衰减尺度 (m/s, ≈10 km/h)
    min_emission_prob: float = 1e-6  # 最低观测概率（触发未发射状态）
    top_k: int = 5                # Viterbi 保留的 top-K 路径数


class HMMMatcher:
    """HMM 地图匹配器"""

    def __init__(self, rn: RoadNetwork, config: Optional[HMMConfig] = None):
        self.rn = rn
        self.cfg = config or HMMConfig()
        # Dijkstra 缓存
        self._sp_cache: dict[tuple, tuple] = {}

    # ---- 公开接口 ------------------------------------------------------------

    def match_trajectory(self, traj: dict) -> list[dict]:
        """
        对单条轨迹的已知点序列进行 HMM 地图匹配。

        Returns:
            [{timestamp, edge_id, projected_x, projected_y, proportion, confidence}, ...]
            仅返回已知点的匹配结果。
        """
        mask = np.asarray(traj["mask"], dtype=bool)
        coords_wgs = np.asarray(traj["coords"])
        timestamps = np.asarray(traj["timestamps"])

        known_coords = coords_wgs[mask]
        known_ts = timestamps[mask]

        if len(known_coords) == 0:
            return []

        # 批量转 UTM
        known_utm = batch_wgs84_to_utm(known_coords)

        # 为每个已知点生成候选列表
        all_candidates = []
        for i in range(len(known_utm)):
            x, y = known_utm[i]
            cands = self._get_candidates(x, y)
            if not cands:
                # 失败回退: 最近邻投影
                cands = [self._fallback_candidate(x, y)]
                logger.debug("Point %d fallback: no candidate within %.0fm",
                           i, self.cfg.candidate_radius)
            all_candidates.append(cands)

        # Viterbi 解码
        best_sequence = self._viterbi(all_candidates, known_utm, known_ts)

        # 构建输出
        result = []
        for i, cand in enumerate(best_sequence):
            confidence = "high" if cand.get("emission", 0) > self.cfg.min_emission_prob else "low"
            result.append({
                "timestamp": known_ts[i],
                "edge_id": cand["edge_id"],
                "projected_x": cand["projected_x"],
                "projected_y": cand["projected_y"],
                "proportion": cand["proportion"],
                "confidence": confidence,
            })
        return result

    # ---- 候选生成 ------------------------------------------------------------

    def _get_candidates(self, x: float, y: float) -> list[dict]:
        """在搜索半径内找到所有候选路段，计算垂直投影"""
        edge_ids = self.rn.query_nearby_edges(x, y, self.cfg.candidate_radius)
        candidates = []
        for eid in edge_ids:
            proj = self.rn.project_point(x, y, eid)
            if proj is None:
                continue
            d = proj["distance"]
            emission = self._emission_prob(d)
            if emission < self.cfg.min_emission_prob:
                continue
            candidates.append({
                "edge_id": eid,
                "projected_x": proj["projected_x"],
                "projected_y": proj["projected_y"],
                "proportion": proj["proportion"],
                "distance": d,
                "emission": emission,
            })
        # 按发射概率降序，保留 top-K
        candidates.sort(key=lambda c: c["emission"], reverse=True)
        return candidates[:self.cfg.max_candidates]

    def _fallback_candidate(self, x: float, y: float) -> dict:
        """失败回退: 全路网最近邻投影（降级为最近邻匹配，标记低置信）"""
        point = Point(x, y)
        idx = self.rn.edge_tree.nearest(point)
        u, v, key = self.rn.edge_tuples[idx]
        edge_id = self.rn.G[u][v][key]["__edge_id__"]
        proj = self.rn.project_point(x, y, edge_id)
        d = proj["distance"] if proj else 999.0
        return {
            "edge_id": edge_id,
            "projected_x": proj["projected_x"] if proj else x,
            "projected_y": proj["projected_y"] if proj else y,
            "proportion": proj["proportion"] if proj else 0.5,
            "distance": d,
            "emission": self.cfg.min_emission_prob,
        }

    # ---- 观测概率 (3.1) ------------------------------------------------------

    def _emission_prob(self, distance: float) -> float:
        """高斯分布观测概率"""
        sigma = self.cfg.sigma
        return np.exp(-0.5 * (distance / sigma) ** 2)

    # ---- 转移概率 (3.2) ------------------------------------------------------

    def _transition_prob(self, cand_a: dict, cand_b: dict, delta_t: float) -> float:
        """
        转移概率 = 路径一致性 × 时间一致性

        3.2.1 路径一致性: 基于最短路径长度与直线距离的比值
        3.2.2 时间一致性: 路径所需平均速度与城市典型速度比较
        """
        # 计算候选点之间的直线距离
        dx = cand_b["projected_x"] - cand_a["projected_x"]
        dy = cand_b["projected_y"] - cand_a["projected_y"]
        straight_dist = np.sqrt(dx * dx + dy * dy)

        # 速度预筛：用直线距离估算速度
        if delta_t > 0:
            approx_speed = straight_dist / delta_t
            if approx_speed > self.cfg.v_max_ms * 1.5:
                return 0.0  # 明显超速，直接丢弃

        # 计算最短路径
        route_length = self._shortest_path_length(cand_a["edge_id"], cand_b["edge_id"])

        if route_length is None or route_length <= 0:
            return _MIN_PROB

        # 路径一致性: exp(-λ * (ratio - 1))
        ratio = route_length / max(straight_dist, 1.0)
        path_consistency = np.exp(-self.cfg.lambda_route * max(0, ratio - 1))

        # 时间一致性: exp(-max(0, v - v_max) / v_scale)
        if delta_t > 0:
            speed = route_length / delta_t
            time_consistency = np.exp(-max(0, speed - self.cfg.v_max_ms) / self.cfg.v_scale_ms)
        else:
            time_consistency = 1.0

        return path_consistency * time_consistency

    # ---- 最短路径 (Dijkstra 缓存) --------------------------------------------

    def _shortest_path_length(self, edge_id_a: int, edge_id_b: int) -> Optional[float]:
        """
        计算两个路段上投影点之间的最短路径长度（米）。

        简化: 近似为路段中点之间的最短路径 + 首尾截取调整。
        对于距离非常近的候选对，直接使用投影点间的路径距离。
        """
        if edge_id_a == edge_id_b:
            return 1.0  # 同路段，路径长度近似（具体调整在步骤4处理）

        cache_key = (edge_id_a, edge_id_b)
        if cache_key in self._sp_cache:
            return self._sp_cache[cache_key]

        # 获取边的端点节点
        ua, va, ka = self.rn.edge_id_map[edge_id_a]
        ub, vb, kb = self.rn.edge_id_map[edge_id_b]

        G = self.rn.G

        # 尝试从 A 的两个端点分别到 B 的两个端点，取最短物理路径
        best_length = float("inf")

        for src in [ua, va]:
            for tgt in [ub, vb]:
                try:
                    path = nx.shortest_path(G, src, tgt, weight="length")
                    # 计算路径总长度（米）
                    total = 0
                    for i in range(len(path) - 1):
                        n1, n2 = path[i], path[i + 1]
                        min_len = float("inf")
                        for k in G[n1][n2]:
                            edge_len = G[n1][n2][k].get("length", 0)
                            if edge_len < min_len:
                                min_len = edge_len
                        total += min_len
                    if total < best_length:
                        best_length = total
                except (nx.NetworkXNoPath, nx.NodeNotFound):
                    continue

        if best_length == float("inf"):
            self._sp_cache[cache_key] = None
            return None

        self._sp_cache[cache_key] = best_length
        return best_length

    # ---- Viterbi 解码 --------------------------------------------------------

    def _viterbi(self, all_candidates: list[list[dict]],
                 known_utm: np.ndarray, known_ts: np.ndarray) -> list[dict]:
        """
        Viterbi 算法解码最优候选序列。

        对每个已知点保留 top-K 候选路径。
        prob[i][j] = emission[i][j] * max_k(prob[i-1][k] * transition[i-1][k][i][j])
        """
        n = len(all_candidates)
        K = self.cfg.top_k

        # 在对数空间计算，避免下溢
        # log_prob[i] = list of (log_total_prob, prev_k, candidate_dict)
        log_probs: list[list[tuple[float, int, dict]]] = []

        # 初始化第一列
        first_col = []
        for cand in all_candidates[0]:
            lp = np.log(max(cand["emission"], _MIN_PROB))
            first_col.append((lp, -1, cand))
        first_col.sort(key=lambda x: x[0], reverse=True)
        log_probs.append(first_col[:K])

        # 递推
        for i in range(1, n):
            dt = float(known_ts[i] - known_ts[i - 1])
            if dt <= 0:
                dt = 1.0

            col = []
            prev_col = log_probs[i - 1]

            for j, cand_j in enumerate(all_candidates[i]):
                emit_lp = np.log(max(cand_j.get("emission", _MIN_PROB), _MIN_PROB))
                best_total = LOG_ZERO
                best_k = -1

                for k, (prev_lp, _, cand_k) in enumerate(prev_col):
                    trans_p = self._transition_prob(cand_k, cand_j, dt)
                    if trans_p <= 0:
                        continue
                    trans_lp = np.log(trans_p)
                    total = prev_lp + trans_lp + emit_lp
                    if total > best_total:
                        best_total = total
                        best_k = k

                if best_k >= 0:
                    col.append((best_total, best_k, cand_j))

            col.sort(key=lambda x: x[0], reverse=True)
            log_probs.append(col[:K])

        # 回溯
        if not log_probs[-1]:
            # Viterbi 完全失败，全线回退
            logger.warning("Viterbi failed for all points, using fallback")
            return [self._fallback_candidate(x, y)
                    for x, y in known_utm]

        best_sequence = [None] * n
        _, prev_k, best_cand = log_probs[-1][0]
        best_sequence[-1] = best_cand

        for i in range(n - 2, -1, -1):
            _, prev_k, best_cand = log_probs[i][prev_k]
            best_sequence[i] = best_cand

        return best_sequence
