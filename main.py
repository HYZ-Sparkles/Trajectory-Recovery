"""
方案一: HMM地图匹配 + 速度模型
主入口 — 步骤7: 结果输出
"""

import csv
import logging
import os
import pickle

import numpy as np

from src.logger import setup_logger, get_logger
from src.osm.road_network import load_or_build
from src.recovery.method1_pipeline import run_pipeline, PipelineConfig

# 全局日志配置（控制台ERROR, 文件INFO及以上）
setup_logger(file_level=logging.INFO)
logger = get_logger("main")


def main():
    base = os.path.dirname(__file__)
    data_path = os.path.join(base, "data", "xian_drive.graphml")
    cache_path = os.path.join(base, "cache", "road_network.pkl")

    logger.info("加载路网...")
    rn = load_or_build(data_path, cache_path)

    cfg = PipelineConfig()
    cfg.hmm.sigma = 6.0
    cfg.hmm.candidate_radius = 40.0
    cfg.path.alpha = 0.4

    out_dir = os.path.join(base, "outputs")
    os.makedirs(out_dir, exist_ok=True)

    for tag, input_f, gt_f in [
        ("val_8", "val_input_8.pkl", "val_gt.pkl"),
        ("val_16", "val_input_16.pkl", "val_gt.pkl"),
    ]:
        input_path = os.path.join(base, "task_A_recovery", input_f)
        gt_path = os.path.join(base, "task_A_recovery", gt_f)

        logger.info("===== 方案一: %s =====", tag)
        print(f"\n{'='*50}")
        print(f"  方案一: {tag}")
        print(f"{'='*50}")

        results = run_pipeline(rn, input_path, gt_path, cfg,50)

        overall = results["overall"]
        logger.info("%s MAE=%.2fm, RMSE=%.2fm, Median=%.2fm, P90=%.2fm, N=%d",
                    tag, overall["mae"], overall["rmse"], overall["median"],
                    overall["p90"], overall["n"])

        if results.get("all_distances"):
            dists = np.array(results["all_distances"])
            logger.info("%s <10m: %.0f%%, <30m: %.0f%%, <60m: %.0f%%, >200m: %.0f%%",
                        tag, (dists < 10).mean() * 100,
                        (dists < 30).mean() * 100,
                        (dists < 60).mean() * 100,
                        (dists > 200).mean() * 100)
            print(f"  MAE={overall['mae']:.1f}m, RMSE={overall['rmse']:.1f}m, "
                  f"<60m: {(dists<60).mean()*100:.0f}%, N={overall['n']}")

        # 步骤7.1: 输出恢复轨迹 pkl（保持原始数据结构）
        if results.get("output_trajs"):
            output_path = os.path.join(out_dir, f"output_{tag}.pkl")
            with open(output_path, "wb") as f:
                pickle.dump(results["output_trajs"], f)
            logger.info("恢复轨迹已保存: %s (%d条)", output_path, len(results["output_trajs"]))

        # 步骤7.2: 轨迹级误差摘要表
        if results.get("traj_errors"):
            summary_path = os.path.join(out_dir, f"trajectory_errors_{tag}.csv")
            with open(summary_path, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=["traj_id", "mae", "rmse", "max", "n_missing"])
                writer.writeheader()
                writer.writerows(results["traj_errors"])
            logger.info("轨迹误差摘要已保存: %s", summary_path)

        # 全局评估
        summary_path = os.path.join(out_dir, f"error_summary_{tag}.csv")
        with open(summary_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["metric", "value"])
            for k, v in overall.items():
                writer.writerow([k, f"{v:.2f}" if isinstance(v, float) else str(v)])
        logger.info("全局评估已保存: %s", summary_path)


if __name__ == "__main__":
    main()
