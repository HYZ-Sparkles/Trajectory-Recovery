"""
日志模块

- 配置 "trajectory_recovery" 父 logger，所有子模块自动继承
- 控制台只输出 ERROR 级别
- 日志文件保存指定等级及以上
- 文件路径: logs/YYYY-MM-DD.log
- 通过 LOG_LEVEL 环境变量或 setup_logger 参数调节文件日志等级
"""

import logging
import os
from datetime import datetime

_DEFAULT_LOG_DIR = "logs"
_PARENT_NAME = "trajectory_recovery"
_LEVEL_MAP = {
    "DEBUG": logging.DEBUG,
    "INFO": logging.INFO,
    "WARN": logging.WARNING,
    "ERROR": logging.ERROR,
}

_configured = False


def setup_logger(
    file_level: int = None,
    save_to_file: bool = True,
    log_dir: str = None,
) -> logging.Logger:
    """
    配置 "trajectory_recovery" 父 logger。

    只需调用一次（通常在 main.py 入口）。所有使用
    logging.getLogger("trajectory_recovery.xxx") 的子模块自动继承配置。

    Args:
        file_level: 文件保存的最低日志等级。
                    默认从 LOG_LEVEL 环境变量读取 (DEBUG/INFO/WARN/ERROR)，
                    再默认 DEBUG。
        save_to_file: 是否保存到文件
        log_dir: 日志目录，默认 "logs"
    """
    global _configured
    parent = logging.getLogger(_PARENT_NAME)

    if _configured and log_dir is None:
        return parent
    # 允许通过指定 log_dir 来重置配置（测试用）

    if file_level is None:
        env_level = os.environ.get("LOG_LEVEL", "DEBUG").upper()
        file_level = _LEVEL_MAP.get(env_level, logging.DEBUG)

    parent.setLevel(logging.DEBUG)
    parent.handlers.clear()

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)-5s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # 控制台 handler —— 只输出 ERROR
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.ERROR)
    console_handler.setFormatter(formatter)
    parent.addHandler(console_handler)

    # 文件 handler —— 保存指定等级及以上
    if save_to_file:
        dir_ = log_dir or _DEFAULT_LOG_DIR
        os.makedirs(dir_, exist_ok=True)
        log_filename = datetime.now().strftime("%Y-%m-%d") + ".log"
        log_path = os.path.join(dir_, log_filename)
        file_handler = logging.FileHandler(log_path, encoding="utf-8")
        file_handler.setLevel(file_level)
        file_handler.setFormatter(formatter)
        parent.addHandler(file_handler)

    _configured = True
    return parent


def get_logger(name: str) -> logging.Logger:
    """
    获取 "trajectory_recovery.<name>" 子 logger。
    自动继承 setup_logger 配置的 handlers。
    """
    return logging.getLogger(f"{_PARENT_NAME}.{name}")
