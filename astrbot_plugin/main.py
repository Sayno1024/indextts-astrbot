"""IndexTTS2 Launcher Plugin - starts/stops the TTS server as a subprocess."""
import asyncio
import os
import subprocess
import sys

from astrbot.api import star, logger


class Main(star.Star):
    def __init__(self, context: star.Context, config: dict | None = None) -> None:
        super().__init__(context, config)
        self.config = config or {}
        self.process: subprocess.Popen | None = None

    async def initialize(self) -> None:
        enabled = self.config.get("enable_server", True)
        if enabled:
            await self._start_server()

    async def terminate(self) -> None:
        await self._stop_server()

    async def _start_server(self) -> None:
        if self.process and self.process.poll() is None:
            logger.info("[IndexTTS] 服务已在运行中")
            return

        project_dir = os.path.expanduser(
            self.config.get("project_dir", "~/mlx-indextts")
        )
        port = str(self.config.get("server_port", 8210))

        if not os.path.isdir(project_dir):
            logger.error(f"[IndexTTS] 项目目录不存在: {project_dir}")
            return

        venv_python = os.path.join(project_dir, ".venv", "bin", "python")
        server_script = os.path.join(project_dir, "server.py")

        if not os.path.isfile(venv_python):
            logger.error(f"[IndexTTS] 虚拟环境不存在: {venv_python}")
            return
        if not os.path.isfile(server_script):
            logger.error(f"[IndexTTS] server.py 不存在: {server_script}")
            return

        logger.info(f"[IndexTTS] 启动 TTS 服务 (端口 {port})...")

        env = os.environ.copy()
        env["HF_HUB_OFFLINE"] = "1"

        self.process = subprocess.Popen(
            [venv_python, server_script],
            cwd=project_dir,
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        # Wait briefly to check it started
        await asyncio.sleep(2)
        if self.process.poll() is not None:
            logger.error(f"[IndexTTS] 服务启动失败，退出码: {self.process.returncode}")
            self.process = None
        else:
            logger.info(f"[IndexTTS] 服务已启动 (PID: {self.process.pid}, 端口: {port})")
            logger.info(f"[IndexTTS] AstrBot OpenAI TTS 配置: api_base=http://localhost:{port}/v1")

    async def _stop_server(self) -> None:
        if not self.process:
            return
        logger.info(f"[IndexTTS] 停止服务 (PID: {self.process.pid})...")
        self.process.terminate()
        try:
            self.process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        logger.info("[IndexTTS] 服务已停止")
        self.process = None