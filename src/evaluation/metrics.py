"""
步骤6: 全局评估与分层分析

- Haversine 距离计算
- MAE / RMSE 总体评估
- 按缺失点数分组统计 (7点/15点)
- 按道路复杂度分层 (简单/中等/困难)
"""

import logging
from typing import Optional

import numpy as np

logger = logging.getLogger("trajectory_recovery.eval")


def haversine_distance(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    """计算两点间的 Haversine 球面距离（米）"""
    R = 6371000.0
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlam = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlam / 2) ** 2
    return R * 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))


def compute_mae_rmse(predicted: np.ndarray, ground_truth: np.ndarray) -> dict:
    """
    计算 MAE 和 RMSE。

    Args:
        predicted: shape (N, 2) WGS-84 [lon, lat]
        ground_truth: shape (N, 2) WGS-84 [lon, lat]
    """
    dists = np.array([
        haversine_distance(predicted[i, 0], predicted[i, 1],
                          ground_truth[i, 0], ground_truth[i, 1])
        for i in range(len(predicted))
    ])
    return {
        "mae": float(np.mean(dists)),
        "rmse": float(np.sqrt(np.mean(dists ** 2))),
        "median": float(np.median(dists)),
        "p90": float(np.percentile(dists, 90)),
        "p95": float(np.percentile(dists, 95)),
        "max": float(np.max(dists)),
        "n": len(dists),
    }


def evaluate_by_segment_length(
    all_results: list[dict],
) -> dict:
    """
    按缺失段点数分组统计。

    all_results: 每个元素包含 {segment_length, distance, ...}
    """
    groups = {}
    for r in all_results:
        sl = r.get("segment_length", 0)
        key = f"{sl}点" if sl > 0 else "unknown"
        if key not in groups:
            groups[key] = []
        groups[key].append(r["distance"])

    report = {}
    for key, dists in groups.items():
        d = np.array(dists)
        report[key] = {
            "mae": float(np.mean(d)),
            "rmse": float(np.sqrt(np.mean(d ** 2))),
            "count": len(d),
        }
    return report


def evaluate_by_complexity(
    all_results: list[dict],
) -> dict:
    """
    按道路复杂度分层统计。

    - 简单: 锚点同路段 (n_edges == 1)
    - 中等: 1~2个路口 (n_edges 2~3)
    - 困难: 3+个路口 (n_edges > 3)
    """
    groups = {"simple": [], "medium": [], "hard": []}
    for r in all_results:
        n_edges = r.get("n_edges", 0)
        if n_edges <= 1:
            groups["simple"].append(r["distance"])
        elif n_edges <= 3:
            groups["medium"].append(r["distance"])
        else:
            groups["hard"].append(r["distance"])

    report = {}
    for key, dists in groups.items():
        if dists:
            d = np.array(dists)
            report[key] = {
                "mae": float(np.mean(d)),
                "rmse": float(np.sqrt(np.mean(d ** 2))),
                "count": len(d),
                "label": {"simple": "简单(同路段)", "medium": "中等(1-2路口)", "hard": "困难(3+路口)"}[key],
            }
    return report


def evaluate_trajectory(pred_coords: np.ndarray, gt_coords: np.ndarray) -> dict:
    """评估单条轨迹的预测结果"""
    mask = ~np.isnan(gt_coords[:, 0]) & ~np.isnan(pred_coords[:, 0])
    if not mask.any():
        return {"mae": None, "rmse": None, "n": 0}

    pred_valid = pred_coords[mask]
    gt_valid = gt_coords[mask]
    return compute_mae_rmse(pred_valid, gt_valid)


def format_report(overall: dict, by_length: dict, by_complexity: dict) -> str:
    """格式化评估报告"""
    lines = []
    lines.append("=" * 50)
    lines.append("评估报告")
    lines.append("=" * 50)
    lines.append(f"\n总体: MAE={overall['mae']:.2f}m, RMSE={overall['rmse']:.2f}m, "
                 f"Median={overall['median']:.2f}m, P95={overall['p95']:.2f}m, N={overall['n']}")

    if by_length:
        lines.append("\n按缺失点数:")
        for key in sorted(by_length.keys()):
            g = by_length[key]
            lines.append(f"  {key}: MAE={g['mae']:.2f}m, RMSE={g['rmse']:.2f}m, N={g['count']}")

    if by_complexity:
        lines.append("\n按道路复杂度:")
        for key in ["simple", "medium", "hard"]:
            if key in by_complexity:
                g = by_complexity[key]
                lines.append(f"  {g['label']}: MAE={g['mae']:.2f}m, RMSE={g['rmse']:.2f}m, N={g['count']}")

    return "\n".join(lines)
