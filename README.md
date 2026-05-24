# IndexTTS2 + AstrBot TTS

基于 [mlx-indextts](https://github.com/solar2ain/mlx-indextts) 的 OpenAI 兼容 TTS 服务，集成中文情绪检测，专为 AstrBot 聊天机器人设计。

## 功能
- OpenAI `/v1/audio/speech` 兼容 API，AstrBot 零改动接入
- 中文关键词自动情绪检测（开心/难过/生气/惊讶/害怕/忧郁/平静）
- 8-bit 量化模型，M4 Mac 16GB 上 RTF ~0.15-0.3x
- 预计算音色特征，启动即用

## 在新 Mac 上重建

```bash
git clone https://github.com/YOUR_USERNAME/indextts-astrbot.git
cd indextts-astrbot
chmod +x setup.sh
./setup.sh
```

> 注意：setup.sh 会自动下载 IndexTTS-2 模型（约 4GB）并转换为 MLX 格式。需要网络连接和 16GB+ 内存的 Apple Silicon Mac。

## 音色克隆

准备一段 5-30 秒的参考音频（WAV 格式），然后：

```bash
cd ~/mlx-indextts
# 修改 precompute_speaker.py 中的 REF_AUDIO 路径
.venv/bin/python precompute_speaker.py
```

## 启动服务

```bash
cd ~/mlx-indextts
HF_HUB_OFFLINE=1 .venv/bin/python server.py
```

服务启动后监听 `http://localhost:8210`。

## AstrBot 配置

1. 安装插件：`cp -r astrbot_plugin ~/.astrbot/data/plugins/indextts_launcher`
2. 在 AstrBot 控制台 → OpenAI TTS 配置：
   - api_base: `http://localhost:8210/v1`
   - model: `indextts2`
   - voice: `luoxina`
   - timeout: 120

## 文件说明

| 文件 | 作用 |
|------|------|
| `server.py` | FastAPI TTS 服务，情绪检测 + 24kHz 输出 |
| `precompute_speaker.py` | 从参考音频预计算音色特征 |
| `setup.sh` | 一键在新 Mac 上重建环境 |
| `astrbot_plugin/` | AstrBot 启停插件 |
| `pyproject.toml` | Python 依赖声明 |