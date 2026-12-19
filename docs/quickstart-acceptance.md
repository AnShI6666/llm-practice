# 5 分钟跑起来验收记录

- 日期：2026-12-19
- 环境：Windows / PowerShell 5.1 / Python 3.13 / Docker Desktop（Compose v5.8.1）
- 验收时 commit：02368b2
- 从 clone 到第一个带引用回答：约 10 分钟
- 验收方式：全新目录 clone + CLI + Docker Compose
- 结论：功能路径通过；卡点已记录并修正 README

## 卡点与修复

1. 新 PowerShell 中 `python` 指向 WindowsApps 坏别名，`python -m venv .venv` 报“系统找不到指定的路径”。
   修复：改用 `py -3.13 -m venv .venv`，并补进 README。

2. 第一次 clone 到的是旧版本，因为本地新 commit 还没 push 到远端。
   修复：先 push，再删除旧目录重新 clone。

3. 直接输入 `uvicorn app.main:app --port 8000` 报“无法将 uvicorn 识别为 cmdlet”。
   修复：激活 `.venv` 后运行，或用完整路径：
   `.\.venv\Scripts\python.exe -m uvicorn app.main:app --port 8000`。

4. 在错误终端目录执行 `docker compose up --build`，报 `no configuration file provided`。
   修复：先 `cd` 到仓库根目录，必要时加 `-f docker-compose.yml`。

5. 原项目 Docker 容器仍占用 8000/8501，访问到的其实是旧服务。
   修复：在原项目执行 `docker compose down`，再在新 clone 中启动。

6. `http://api:8000`、`http://0.0.0.0:8000`、容器内网 `172.x` 地址在宿主机浏览器打不开。
   修复：改用宿主机地址：
   界面 `http://localhost:8501`，API 文档 `http://127.0.0.1:8000/docs`。

7. 建索引时 ZHIPU 返回 401（key 未更新或配置错误）。
   修复：重新配置 `.env` 中的 `ZHIPU_API_KEY` 后重新建索引。

## 改了什么

- README 的 5 分钟章节补充了 `py -3.13` 和 clone 目录说明；
- 新增本验收记录；
- 未修改核心代码。

## 验收结果

- `http://localhost:8501` 能打开并问答：通过
- `http://127.0.0.1:8000/docs` 能打开：通过
- `/health` 返回 `n_chunks=40`：通过
- 全新目录能完成 clone、安装、建索引、问答：通过