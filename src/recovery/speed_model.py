"""
步骤5: 速度建模与缺失点坐标分配

5.1 入口速度估计 V_A (取前2~3个已知匹配点的平均速度)
5.2 出口速度估计 V_B (取后2~3个已知匹配点的平均速度)
5.3 路径长度校验 (匀变速关系, 30%偏差阈值)
5.4 速度-时间函数 (线性过渡)
5.5 沿路径分配缺失点 (游标插值)
5.6 终点闭合校验
"""

import logging
from typing import Optional

import numpy as np
from shapely.geometry import LineString, Point

from src.io.coords import utm_to_wgs84

logger = logging.getLogger("trajectory_recovery.speed")


class SpeedConfig:
    """速度模型参数"""
    window_size: int = 3           # 速度估算窗口（前后各取点数）
    deviation_threshold: float = 0.3  # 路径长度偏差阈值 (30%)
    min_speed_ms: float = 1.0     # 最低速度 (m/s)
    max_speed_ms: float = 22.0    # 最高速度 (m/s, ≈80 km/h)
    closure_warn: float = 20.0    # 闭合校验警告阈值 (m)
    closure_fallback: float = 50.0  # 闭合校验回退阈值 (m)


def estimate_speeds(matched_points: list[dict],
                    cfg: Optional[SpeedConfig] = None) -> list[dict]:
    """
    对已匹配的已知点序列估算相邻点之间的行驶速度。

    对每个已知点（除最后一个），计算它与下一个已知点之间的:
    - 最短路径长度 (基于 edge_id 在路网中搜索)
    - 行驶速度 = 路径长度 / 时间差

    在 matched_points 中原地添加 'speed_to_next' 字段。

    Returns:
        matched_points (已原地修改)
    """
    cfg = cfg or SpeedConfig()
    for i in range(len(matched_points) - 1):
        a = matched_points[i]
        b = matched_points[i + 1]
        dt = b["timestamp"] - a["timestamp"]
        if dt <= 0:
            a["speed_to_next"] = cfg.min_speed_ms
            continue
        # 直线距离 / Δt 作为近似速度（后续可由路径重建精化）
        dx = b["projected_x"] - a["projected_x"]
        dy = b["projected_y"] - a["projected_y"]
        dist = np.sqrt(dx * dx + dy * dy)
        speed = dist / dt
        speed = np.clip(speed, cfg.min_speed_ms, cfg.max_speed_ms)
        a["speed_to_next"] = speed

    # 最后一个点用前一个点的速度
    if len(matched_points) >= 2:
        matched_points[-1]["speed_to_next"] = matched_points[-2].get("speed_to_next", cfg.min_speed_ms)
    elif len(matched_points) == 1:
        matched_points[0]["speed_to_next"] = cfg.min_speed_ms

    return matched_points


def get_anchor_speed(matched_points: list[dict], anchor_idx: int,
                     is_start: bool, cfg: SpeedConfig) -> float:
    """
    估算锚点速度 V_A 或 V_B。

    5.1 V_A: 取 A 点前 2~3 个已知点的平均速度; 若 A 为轨迹起点 → 用其后点
    5.2 V_B: 取 B 点后 2~3 个已知点的平均速度; 若 B 为轨迹终点 → 用其前点
    """
    window = cfg.window_size
    speeds = []

    if is_start:
        # V_A: 优先用 A 之前的点
        start_idx = max(0, anchor_idx - window)
        for i in range(start_idx, anchor_idx):
            s = matched_points[i].get("speed_to_next")
            if s is not None:
                speeds.append(s)
        if not speeds:
            # A 是轨迹起点，用之后的点
            end_idx = min(len(matched_points), anchor_idx + window + 1)
            for i in range(anchor_idx + 1, end_idx):
                s = matched_points[i].get("speed_to_next")
                if s is not None:
                    speeds.append(s)
    else:
        # V_B: 优先用 B 之后的点
        end_idx = min(len(matched_points), anchor_idx + window + 1)
        for i in range(anchor_idx, end_idx):
            s = matched_points[i].get("speed_to_next")
            if s is not None:
                speeds.append(s)
        if not speeds:
            # B 是轨迹终点，用之前的点
            start_idx = max(0, anchor_idx - window)
            for i in range(start_idx, anchor_idx):
                s = matched_points[i].get("speed_to_next")
                if s is not None:
                    speeds.append(s)

    if speeds:
        return float(np.mean(speeds))
    return cfg.min_speed_ms


def allocate_coordinates(
    A: dict, B: dict,
    segments: list[dict],
    missing_timestamps: np.ndarray,
    matched_points: list[dict],
    anchor_a_idx: int, anchor_b_idx: int,
    rn,  # RoadNetwork (used for edge geometry lookup)
    cfg: Optional[SpeedConfig] = None,
) -> np.ndarray:
    """
    沿路径分配缺失点坐标。

    Args:
        A, B: 锚点信息 {timestamp, projected_x, projected_y, proportion, edge_id}
        segments: 步骤4生成的路段序列
        missing_timestamps: 缺失时刻数组 (Unix秒)
        matched_points: 整条轨迹的 HMM 匹配结果
        anchor_a_idx: A 在 matched_points 中的索引
        anchor_b_idx: B 在 matched_points 中的索引

    Returns:
        shape (n_missing, 2) 的 WGS-84 坐标数组
    """
    cfg = cfg or SpeedConfig()

    # 5.1 + 5.2 速度估计
    V_A = get_anchor_speed(matched_points, anchor_a_idx, is_start=True, cfg=cfg)
    V_B = get_anchor_speed(matched_points, anchor_b_idx, is_start=False, cfg=cfg)

    # 5.3 路径总长度
    L = sum(seg["effective_length"] for seg in segments)
    T = B["timestamp"] - A["timestamp"]
    if T <= 0:
        T = 1.0

    # 匀变速校验
    L_theory = (V_A + V_B) / 2 * T
    if L > 0:
        deviation = abs(L - L_theory) / L
    else:
        deviation = 1.0

    if deviation > cfg.deviation_threshold:
        # 固定 V_A 和 L，反解 V_B'
        V_B_new = 2 * L / T - V_A
        # 约束在合理范围内 [min_speed_ms, max_speed_ms]
        V_B_new = max(cfg.min_speed_ms, min(V_B_new, cfg.max_speed_ms))
        # 如果约束截断后 L_theory 仍无法覆盖 L, 回退到匀速
        L_check = (V_A + V_B_new) / 2 * T
        if L > 0 and abs(L - L_check) / L > cfg.deviation_threshold:
            V_uniform = L / T
            V_uniform = max(cfg.min_speed_ms, min(V_uniform, cfg.max_speed_ms))
            V_A = V_B_new = V_uniform
            logger.debug("Speed fallback to uniform: V=%.2f m/s, L=%.0fm, T=%.0fs",
                        V_uniform, L, T)
        else:
            V_B = V_B_new
            logger.debug("Speed adjusted: V_A=%.2f, V_B %.2f→%.2f, deviation=%.1f%%",
                        V_A, V_B, V_B_new, deviation * 100)

    # 5.4 速度-时间函数: v(t) = V_A + (V_B - V_A) * (t - t_A) / T
    # 5.5 沿路径分配缺失点
    missing_utm = _walk_along_segments(A, V_A, V_B, T, segments, missing_timestamps)

    # 5.6 终点闭合校验
    closure_dist = np.sqrt(
        (missing_utm[-1, 0] - B["projected_x"]) ** 2 +
        (missing_utm[-1, 1] - B["projected_y"]) ** 2
    )
    if closure_dist > cfg.closure_fallback:
        logger.warning("Closure check failed: %.1fm > %.0fm, retry with uniform speed",
                      closure_dist, cfg.closure_fallback)
        # 回退: 在路段序列上均匀分配
        missing_utm = _walk_along_segments_uniform(A, B, segments, missing_timestamps)
    elif closure_dist > cfg.closure_warn:
        logger.debug("Closure distance: %.1fm (warn threshold %.0fm)",
                    closure_dist, cfg.closure_warn)

    # UTM → WGS-84
    result_wgs = np.zeros((len(missing_timestamps), 2))
    for i, (x, y) in enumerate(missing_utm):
        lon, lat = utm_to_wgs84(x, y)
        result_wgs[i] = [lon, lat]

    return result_wgs


# ---- 游标插值 (基于多段线) ------------------------------------------------

def _build_polyline(segments) -> tuple[np.ndarray, np.ndarray]:
    """
    将路段序列拼接为完整的 UTM 多段线。

    每个路段按其 geometry_wkt 和起止比例裁剪后拼接。

    Returns:
        poly_xy: (M, 2) 多段线顶点坐标 (UTM)
        cum_dist: (M,)  每个顶点处的累计距离
    """
    all_pts = []
    for seg in segments:
        line = _wkt_to_linestring(seg["geometry_wkt"])
        if line is None or line.length <= 0:
            continue
        sp, ep = seg["start_prop"], seg["end_prop"]
        direction = seg.get("direction", 1)

        # 确保 sp <= ep 用于几何裁剪（之后根据方向反转点序）
        if sp > ep:
            sp, ep = ep, sp

        # 裁剪: 截取 [sp, ep] 之间的子线段
        if sp <= 0 and ep >= 1.0:
            pts = list(line.coords)
        else:
            start_pt = line.interpolate(sp, normalized=True)
            end_pt = line.interpolate(ep, normalized=True)
            pts = [start_pt.coords[0]]
            for coord in line.coords:
                pt_proj = line.project(Point(coord), normalized=True)
                if sp < pt_proj < ep:
                    pts.append(coord)
            pts.append(end_pt.coords[0])

        # 反向行驶时反转点序，确保多段线从 start_prop 走向 end_prop
        if direction == -1:
            pts = list(reversed(pts))

        all_pts.extend(pts)

    if len(all_pts) < 2:
        return np.array([[0, 0], [1, 0]]), np.array([0, 1])

    poly = np.array(all_pts)
    # 累计距离
    diffs = np.diff(poly, axis=0)
    seg_dists = np.sqrt((diffs ** 2).sum(axis=1))
    cum_dist = np.concatenate([[0], np.cumsum(seg_dists)])
    return poly, cum_dist


def _interpolate_on_polyline(poly: np.ndarray, cum_dist: np.ndarray, target_dist: float):
    """在多段线上按距离插值，返回 (x, y)"""
    if target_dist <= 0:
        return poly[0].copy()
    if target_dist >= cum_dist[-1]:
        return poly[-1].copy()
    idx = np.searchsorted(cum_dist, target_dist) - 1
    idx = max(0, min(idx, len(cum_dist) - 2))
    frac = (target_dist - cum_dist[idx]) / max(cum_dist[idx + 1] - cum_dist[idx], 1e-6)
    return poly[idx] + frac * (poly[idx + 1] - poly[idx])


def _walk_along_segments(A, V_A, V_B, T, segments, missing_ts):
    """匀变速沿多段线分配坐标"""
    poly, cum_dist = _build_polyline(segments)
    total_len = cum_dist[-1]
    if total_len <= 0:
        total_len = 1.0

    n = len(missing_ts)
    result = np.zeros((n, 2))
    t_A = A["timestamp"]

    prev_t = t_A
    current_dist = 0.0  # 从 A 出发累计走过的绝对距离

    for i, t_k in enumerate(missing_ts):
        dt = t_k - prev_t
        if dt <= 0:
            dt = 0.1

        # 当前速度（匀变速）
        v_now = V_A + (V_B - V_A) * (t_k - t_A) / T
        v_avg = (V_A + (V_A + (V_B - V_A) * (prev_t - t_A) / T) + v_now) / 2
        # 简化: v_avg 用 prev 和 now 的平均
        v_prev = V_A + (V_B - V_A) * (prev_t - t_A) / T
        v_avg = (v_prev + v_now) / 2

        current_dist += v_avg * dt
        result[i] = _interpolate_on_polyline(poly, cum_dist, current_dist)

        prev_t = t_k

    return result


def _walk_along_segments_uniform(A, B, segments, missing_ts):
    """后备: 沿多段线均匀分配坐标"""
    poly, cum_dist = _build_polyline(segments)
    total_len = cum_dist[-1]
    if total_len <= 0:
        total_len = 1.0

    n = len(missing_ts)
    result = np.zeros((n, 2))
    t_A, t_B = A["timestamp"], B["timestamp"]
    T = max(t_B - t_A, 1.0)

    for i, t_k in enumerate(missing_ts):
        frac = (t_k - t_A) / T
        target_dist = frac * total_len
        target_dist = np.clip(target_dist, 0, total_len)
        result[i] = _interpolate_on_polyline(poly, cum_dist, target_dist)

    return result


def _wkt_to_linestring(wkt: str) -> LineString:
    """WKT → LineString"""
    if not wkt:
        return None
    try:
        from shapely import wkt as shapely_wkt
        return shapely_wkt.loads(wkt)
    except Exception:
        # 手动解析
        s = wkt.replace("LINESTRING (", "").replace(")", "")
        pts = []
        for p in s.split(","):
            vals = p.strip().split()
            if len(vals) >= 2:
                pts.append((float(vals[0]), float(vals[1])))
        return LineString(pts) if len(pts) >= 2 else None
