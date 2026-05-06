"""
轨迹修复项目入口
"""

from datetime import date
from pathlib import Path
from src.logger import setup_logger

log_dir = Path(__file__).parent / "logs"
log_dir.mkdir(exist_ok=True)
log_file = log_dir / f"{date.today().isoformat()}.log"

logger = setup_logger(__name__, str(log_file))


def main():
    logger.info("项目启动")
    logger.warning("测试警告")
    logger.error("测试错误")


if __name__ == "__main__":
    main()
