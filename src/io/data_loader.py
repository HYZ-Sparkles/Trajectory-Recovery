"""
数据加载模块

- 读取 pickle 文件（兼容 numpy 2.x 生成的 pkl 在 numpy 1.26.4 下读取）
- 提取已知点（mask=True）
- 识别缺失段
"""

import importlib
import logging
import pickle
import sys
from typing import Optional

import numpy as np

logger = logging.getLogger("trajectory_recovery.io")


class _NumpyCompatUnpickler(pickle.Unpickler):
    """
    自定义 Unpickler，拦截 find_class 以重映射 numpy 2.x 的模块路径到 numpy 1.x。
    numpy 2.x 使用 numpy._core.*，而 numpy 1.26.4 使用 numpy.core.*。
    """

    _REMAP = {
        "numpy._core.numeric": "numpy.core.numeric",
        "numpy._core.multiarray": "numpy.core.multiarray",
        "numpy._core._multiarray_umath": "numpy.core._multiarray_umath",
        "numpy._core._methods": "numpy.core._methods",
        "numpy._core.fromnumeric": "numpy.core.fromnumeric",
        "numpy._core.shape_base": "numpy.core.shape_base",
        "numpy._core.records": "numpy.core.records",
        "numpy._core.defchararray": "numpy.core.defchararray",
    }

    def find_class(self, module, name):
        if module in self._REMAP:
            module = self._REMAP[module]
        elif module.startswith("numpy._core"):
            module = "numpy.core" + module[len("numpy._core"):]
        return super().find_class(module, name)


def _patch_numpy_compat():
    """预加载 numpy.core 子模块，确保 Unpickler 能找到它们。"""
    for mod in [
        "numpy.core.numeric",
        "numpy.core.multiarray",
        "numpy.core._multiarray_umath",
        "numpy.core._methods",
        "numpy.core.fromnumeric",
        "numpy.core.shape_base",
        "numpy.core.records",
        "numpy.core.defchararray",
    ]:
        try:
            importlib.import_module(mod)
        except ImportError:
            pass

    # 为 numpy._core 创建 sys.modules 别名
    sys.modules.setdefault("numpy._core", np.core)
    for mod_name in list(sys.modules.keys()):
        if mod_name.startswith("numpy.core."):
            alias = "numpy._core" + mod_name[len("numpy.core"):]
            sys.modules.setdefault(alias, sys.modules[mod_name])


def load_pickle(path: str) -> list[dict]:
    """
    加载 pickle 文件。
    自动处理 numpy 2.x 生成的 pkl 在 numpy 1.26.4 下的兼容性问题。
    """
    logger.info("Loading pickle from: %s", path)
    _patch_numpy_compat()
    with open(path, "rb") as f:
        data = _NumpyCompatUnpickler(f).load()
    logger.info("Loaded %d trajectories", len(data))
    return data


def get_known_mask(traj: dict) -> np.ndarray:
    """
    获取轨迹中已知点的布尔 mask。
    mask=True 的点坐标有效，mask=False 的点坐标缺失（NaN）。
    优先使用数据自带的 mask 字段，否则通过 NaN 检测推断。
    """
    if "mask" in traj:
        return np.asarray(traj["mask"], dtype=bool)
    coords = np.asarray(traj["coords"])
    mask = ~np.isnan(coords[:, 0]) & ~np.isnan(coords[:, 1])
    return mask


def get_missing_segments(
    traj: dict,
) -> list[dict]:
    """
    识别轨迹中所有缺失段。

    每个缺失段由连续 mask=False 的点组成，包含其锚点（入口和出口已知点）。

    Returns:
        list of dict，每个 dict 包含:
            - start_idx: 缺失段第一个缺失点的索引
            - end_idx: 缺失段最后一个缺失点的索引（含）
            - missing_count: 缺失点数
            - anchor_a_idx: 入口已知点索引（可能为 None）
            - anchor_b_idx: 出口已知点索引（可能为 None）
            - duration: 缺失时长（秒），基于锚点时间戳
    """
    mask = get_known_mask(traj)
    coords = np.asarray(traj["coords"])
    timestamps = np.asarray(traj["timestamps"])
    n = len(mask)

    segments = []
    i = 0
    while i < n:
        if not mask[i]:
            start = i
            while i < n and not mask[i]:
                i += 1
            end = i - 1
            anchor_a = start - 1 if start > 0 else None
            anchor_b = end + 1 if end + 1 < n else None

            duration = None
            if anchor_a is not None and anchor_b is not None:
                duration = float(timestamps[anchor_b] - timestamps[anchor_a])

            segments.append({
                "start_idx": start,
                "end_idx": end,
                "missing_count": end - start + 1,
                "anchor_a_idx": anchor_a,
                "anchor_b_idx": anchor_b,
                "duration": duration,
            })
        else:
            i += 1

    return segments


def get_trajectory_stats(traj: dict) -> dict:
    """
    返回单条轨迹的基本统计信息。
    """
    mask = get_known_mask(traj)
    timestamps = np.asarray(traj["timestamps"])
    total_points = len(mask)
    known_points = int(mask.sum())
    missing_points = total_points - known_points

    known_ts = timestamps[mask]
    if len(known_ts) >= 2:
        intervals = np.diff(known_ts)
        mean_interval = float(np.mean(intervals))
        std_interval = float(np.std(intervals))
    else:
        mean_interval = None
        std_interval = None

    segments = get_missing_segments(traj)

    return {
        "total_points": total_points,
        "known_points": known_points,
        "missing_points": missing_points,
        "missing_rate": missing_points / total_points if total_points > 0 else 0,
        "mean_interval": mean_interval,
        "std_interval": std_interval,
        "missing_segments": len(segments),
        "max_missing_segment_len": max((s["missing_count"] for s in segments), default=0),
        "max_missing_duration": max(
            (s["duration"] for s in segments if s["duration"] is not None), default=None
        ),
    }
