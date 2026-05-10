# 西安出租车轨迹修复项目 (Trajectory Recovery)

## 项目背景

**任务**: 基于2016年10月西安市出租车GPS轨迹数据，修复缺失的GPS点。

**数据**:
- `task_A_recovery/`: 验证集输入 (`val_input_8.pkl`, `val_input_16.pkl`) 与真值 (`val_gt.pkl`)
- 8秒采样: 约119秒间隔，缺失段固定7个点
- 16秒采样: 约226秒间隔，缺失段约14个点
- 坐标系: WGS-84

**评测**: Haversine距离的MAE和RMSE

---

## 代码结构

```
code_mine/
├── main.py                         # 入口（方案一执行）
├── src/
│   ├── __init__.py
│   ├── logger.py                   # 日志模块（setup_logger）
│   ├── io/
│   │   ├── coords.py               # 坐标转换（WGS84 ↔ UTM）
│   │   └── data_loader.py          # pickle数据加载、mask处理
│   ├── osm/
│   │   └── road_network.py         # OSM路网加载与构建
│   ├── map_matching/
│   │   └── hmm_matcher.py          # HMM地图匹配（FMM算法）
│   ├── recovery/
│   │   ├── method1_pipeline.py     # 方案一流水线编排（步骤2~7）
│   │   ├── path_reconstruction.py  # 路径重建（Dijkstra最短路）
│   │   ├── speed_model.py          # 速度模型与坐标分配
│   └── evaluation/
│       └── metrics.py              # MAE/RMSE/Haversine计算
├── test/                           # 测试文件（调试用）
├── task_A_recovery/                # 数据集
│   ├── val_input_8.pkl
│   ├── val_input_16.pkl
│   └── val_gt.pkl
├── data/
│   └── xian_drive.graphml           # OSM路网图
├── cache/
│   └── road_network.pkl            # 缓存的路网结构
├── outputs/                        # 输出结果
├── figures/                        # 探索性可视化
└── memory/                         # 建模计划与笔记
```
注意：只上传了代码相关文件。
---

## 环境配置

```bash
# 使用uv安装依赖
uv sync
```

---

## 运行方式

### 方案一（HMM地图匹配 + 速度模型）

```bash
cd code_mine
uv run main.py # 关于输入数据的调整需要自行在main.py中修改读取文件
```

输出:
- `outputs/output_val_8.pkl` — 恢复后的轨迹
- `outputs/trajectory_errors_val_8.csv` — 每条轨迹的误差
- `outputs/error_summary_val_8.csv` — 全局评估指标

---

## 建模流程（步骤）
详见 `memory/方案一建模.md`