# 日志文件用法

## 配置

- 模块：`src.logger`
- 函数：`setup_logger(name, log_file, level=INFO, console_level=WARNING)`

## 约定

- 日志文件保存路径：`logs/{日期}.log`（如 `logs/2026-05-06.log`）
- 控制台输出级别：`WARNING` 及以上
- 文件记录级别：`INFO` 及以上
