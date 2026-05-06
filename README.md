此文件介绍代码结构与运行

代码结构：
 code_mine/
     ├── main.py                    # 入口
     ├── src/
     │   ├── __init__.py
     │   ├── logger.py              # 日志模块
     │   ├── loader.py              # 数据加载
     │   ├── map_matching.py        # 地图匹配（FMM）
     │   ├── path_finder.py         # 路径搜索
     │   ├── speed_model.py         # 速度建模
     │   ├── recovery.py            # 轨迹修复
     │   └── evaluate.py            # 评测
     ├── logs/                      # 日志以及调试文件输出
     ├── outputs/                   # 输出
     ├── figures/                   # 图表
     └── ...                        # 数据