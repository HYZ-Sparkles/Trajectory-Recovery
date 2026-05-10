"""
方案一完整流程编排 (步骤2~7)

流程: 数据预处理 → HMM匹配 → 路径重建 → 速度建模 → 评估 → 输出
"""

import sys

import logging
import os
import pickle
from typing import Optional

import numpy as np

from src.io.data_loader import load_pickle, get_known_mask, get_missing_segments
from src.io.coords import batch_wgs84_to_utm
from src.osm.road_network import RoadNetwork
from src.map_matching.hmm_matcher import HMMMatcher, HMMConfig
from src.recovery.path_reconstruction import reconstruct_path, PathConfig
from src.recovery.speed_model import (
    estimate_speeds, get_anchor_speed, allocate_coordinates, SpeedConfig,
)
from src.evaluation.metrics import (
    compute_mae_rmse, evaluate_by_segment_length, evaluate_by_complexity,
    format_report,
)

logger = logging.getLogger("trajectory_recovery.pipeline")


class PipelineConfig:
    """方案一流水线配置"""
    hmm: HMMConfig = None
    path: PathConfig = None
    speed: SpeedConfig = None
    output_dir: str = "outputs"

    def __init__(self):
        self.hmm = HMMConfig()
        self.path = PathConfig()
        self.speed = SpeedConfig()


def run_pipeline(
    rn: RoadNetwork,
    input_path: str,
    gt_path: str,
    config: Optional[PipelineConfig] = None,
    max_trajectories: Optional[int] = None,
) -> dict:
    """
    执行方案一完整流程。

    Args:
        rn: 预处理后的路网
        input_path: val_input pkl 路径
        gt_path: val_gt pkl 路径
        config: 参数配置
        max_trajectories: 限制处理的轨迹数（用于测试）

    Returns:
        {overall_metrics, by_length, by_complexity, all_distances}
    """
    cfg = config or PipelineConfig()

    # 步骤2: 加载数据
    logger.info("Loading input from %s", input_path)
    input_trajs = load_pickle(input_path)
    logger.info("Loading ground truth from %s", gt_path)
    gt_trajs = load_pickle(gt_path)

    n = len(input_trajs)
    if max_trajectories:
        n = min(n, max_trajectories)

    logger.info("Processing %d trajectories", n)

    # HMM 匹配器
    matcher = HMMMatcher(rn, cfg.hmm)

    all_distances = []       # 每个缺失点的误差距离
    all_segment_info = []    # 每个缺失段的元信息
    traj_errors = []         # 每条轨迹的误差摘要
    output_trajs = []        # 填充后的轨迹 (用于步骤7输出)

    bar_width = 40
    for ti in range(n):
        # 进度条
        pct = (ti + 1) / n
        filled = int(bar_width * pct)
        bar = "█" * filled + "░" * (bar_width - filled)
        sys.stderr.write(f"\r  [{bar}] {ti+1}/{n} ({pct*100:.0f}%)")
        sys.stderr.flush()

        traj_in = input_trajs[ti]
        traj_gt = gt_trajs[ti]

        # 复制输入轨迹用于填充（保持原始数据结构）
        traj_out = {
            "traj_id": traj_in.get("traj_id", ti),
            "coords": np.asarray(traj_in["coords"], dtype=float).copy(),
            "timestamps": traj_in["timestamps"],
        }

        coords_gt = np.asarray(traj_gt["coords"], dtype=float)
        timestamps = np.asarray(traj_in["timestamps"])
        mask = get_known_mask(traj_in)
        traj_error_dists = []

        # 步骤3: HMM 匹配已知点
        matched = matcher.match_trajectory(traj_in)
        if len(matched) < 2:
            output_trajs.append(traj_out)  # 未修复也保留
            continue

        # 估算已知点间速度（用于锚点速度估计）
        matched = estimate_speeds(matched, cfg.speed)

        # 建立已知点索引 → matched 索引的映射
        known_indices = np.where(mask)[0]
        idx_to_match = {known_indices[i]: i for i in range(len(known_indices))}

        # 步骤4+5: 处理每个缺失段
        missing_segments = get_missing_segments(traj_in)

        for seg in missing_segments:
            a_idx = seg["anchor_a_idx"]
            b_idx = seg["anchor_b_idx"]
            if a_idx is None or b_idx is None:
                continue

            # 锚点在 matched 中的位置
            ma_idx = idx_to_match.get(a_idx)
            mb_idx = idx_to_match.get(b_idx)
            if ma_idx is None or mb_idx is None:
                continue

            A = matched[ma_idx]
            B = matched[mb_idx]

            # 步骤4: 路径重建
            segments = reconstruct_path(A, B, rn, cfg.path)
            if not segments:
                continue

            # 步骤5: 坐标分配
            missing_ts = timestamps[seg["start_idx"]:seg["end_idx"] + 1]
            pred_wgs = allocate_coordinates(
                A, B, segments, missing_ts,
                matched, ma_idx, mb_idx, rn, cfg.speed,
            )

            # 填充预测坐标到 traj_out
            for k, idx in enumerate(range(seg["start_idx"], seg["end_idx"] + 1)):
                traj_out["coords"][idx] = pred_wgs[k]

            # 与 GT 比较
            for k, idx in enumerate(range(seg["start_idx"], seg["end_idx"] + 1)):
                if idx < len(coords_gt):
                    from src.evaluation.metrics import haversine_distance
                    d = haversine_distance(
                        pred_wgs[k, 0], pred_wgs[k, 1],
                        coords_gt[idx, 0], coords_gt[idx, 1],
                    )
                    all_distances.append(d)
                    traj_error_dists.append(d)
                    all_segment_info.append({
                        "distance": d,
                        "segment_length": seg["missing_count"],
                        "n_edges": len(segments),
                    })

        # 记录轨迹级误差
        if traj_error_dists:
            errs = np.array(traj_error_dists)
            traj_errors.append({
                "traj_id": traj_in.get("traj_id", ti),
                "mae": float(np.mean(errs)),
                "rmse": float(np.sqrt(np.mean(errs ** 2))),
                "max": float(np.max(errs)),
                "n_missing": len(errs),
            })

        output_trajs.append(traj_out)

    sys.stderr.write("\n")  # 进度条换行
    sys.stderr.flush()

    # 步骤6: 评估
    if not all_distances:
        logger.warning("No valid predictions to evaluate")
        return {"overall": {"mae": 999, "rmse": 999, "n": 0}, "by_length": {}, "by_complexity": {}}

    dists = np.array(all_distances)
    overall = {
        "mae": float(np.mean(dists)),
        "rmse": float(np.sqrt(np.mean(dists ** 2))),
        "median": float(np.median(dists)),
        "p90": float(np.percentile(dists, 90)),
        "p95": float(np.percentile(dists, 95)),
        "max": float(np.max(dists)),
        "n": len(dists),
    }
    by_length = evaluate_by_segment_length(all_segment_info)
    by_complexity = evaluate_by_complexity(all_segment_info)

    logger.info(format_report(overall, by_length, by_complexity))

    return {
        "overall": overall,
        "by_length": by_length,
        "by_complexity": by_complexity,
        "all_distances": all_distances,
        "traj_errors": traj_errors,
        "output_trajs": output_trajs,
    }
