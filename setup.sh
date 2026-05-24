#!/bin/bash
set -euo pipefail

# ============================================================
# IndexTTS2 + AstrBot TTS — 一键重建脚本
# 在新 Mac (Apple Silicon, 16GB+) 上运行此脚本即可完整搭建
# ============================================================

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

log()  { echo -e "${GREEN}[OK]${NC} $*"; }
warn() { echo -e "${YELLOW}[!!]${NC} $*"; }
err()  { echo -e "${RED}[ERR]${NC} $*"; exit 1; }

PROJECT_DIR="$HOME/mlx-indextts"
REPO_URL="https://github.com/solar2ain/mlx-indextts.git"
MODEL_DIR="$PROJECT_DIR/models/mlx-indexTTS-2.0"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

echo "============================================"
echo " IndexTTS2 + AstrBot TTS 一键重建"
echo "============================================"
echo ""

# ---- 1. 克隆上游 mlx-indextts ----
if [ ! -d "$PROJECT_DIR" ]; then
    log "克隆上游项目: $REPO_URL"
    git clone "$REPO_URL" "$PROJECT_DIR"
else
    warn "项目目录已存在: $PROJECT_DIR，跳过克隆"
fi

# ---- 2. 复制自定义文件 ----
log "复制 server.py / precompute_speaker.py 到项目目录"
cp "$SCRIPT_DIR/server.py" "$PROJECT_DIR/"
cp "$SCRIPT_DIR/precompute_speaker.py" "$PROJECT_DIR/"

# ---- 3. 创建虚拟环境 & 安装依赖 ----
cd "$PROJECT_DIR"

if [ ! -d ".venv" ]; then
    log "创建 Python 虚拟环境"
    python3 -m venv .venv
fi

log "安装 Python 依赖 (使用清华镜像)"
export UV_INDEX_URL="https://pypi.tuna.tsinghua.edu.cn/simple"
.venv/bin/pip install uv 2>/dev/null || true
.venv/bin/pip install --upgrade pip

# 安装核心依赖
.venv/bin/pip install \
    mlx numpy sentencepiece soundfile pyyaml tqdm \
    "huggingface-hub>=0.20" wetext psutil bigvgan \
    fastapi uvicorn pydantic librosa \
    -i "$UV_INDEX_URL"

# 安装 MLX 转换所需依赖
.venv/bin/pip install \
    torch torchaudio transformers safetensors omegaconf \
    -i "$UV_INDEX_URL"

log "依赖安装完成"

# ---- 4. 下载 IndexTTS-2 模型 (从 ModelScope) ----
if [ ! -f "$MODEL_DIR/gpt.safetensors" ]; then
    log "从 ModelScope 下载 IndexTTS-2 模型"
    .venv/bin/pip install modelscope -i "$UV_INDEX_URL"

    mkdir -p "$PROJECT_DIR/checkpoints/IndexTTS-2"
    .venv/bin/python -c "
from modelscope import snapshot_download
snapshot_download('IndexTeam/IndexTTS-2', local_dir='checkpoints/IndexTTS-2')
"
    log "模型下载完成"

    # ---- 5. 转换为 MLX 格式 (8-bit) ----
    log "转换模型到 MLX 格式 (8-bit 量化，约需 2-5 分钟)"
    export HF_ENDPOINT="https://hf-mirror.com"
    .venv/bin/python mlx_indextts/convert_v2.py \
        --input_dir checkpoints/IndexTTS-2 \
        --output_dir "$MODEL_DIR" \
        --quantize_bits 8
    log "MLX 转换完成"
else
    warn "模型已存在: $MODEL_DIR，跳过下载和转换"
fi

# ---- 6. 预计算音色 (需要参考音频) ----
echo ""
log "============================================"
log " 基础环境搭建完成！"
log "============================================"
echo ""
warn "下一步: 准备参考音频并生成音色文件"
echo ""
echo "  1. 将参考音频放到 $HOME/qwen3-tts/reference.wav"
echo "     (或修改 precompute_speaker.py 中的 REF_AUDIO 路径)"
echo ""
echo "  2. 运行音色预计算:"
echo "     cd $PROJECT_DIR"
echo "     .venv/bin/python precompute_speaker.py"
echo ""
echo "  3. 启动 TTS 服务:"
echo "     cd $PROJECT_DIR"
echo "     HF_HUB_OFFLINE=1 .venv/bin/python server.py"
echo ""
echo "  4. 安装 AstrBot 插件:"
echo "     cp -r $SCRIPT_DIR/astrbot_plugin ~/.astrbot/data/plugins/indextts_launcher"
echo ""
echo "  5. 在 AstrBot 中启用插件并配置 OpenAI TTS:"
echo "     api_base: http://localhost:8210/v1"
echo "     model: indextts2"
echo "     voice: luoxina"
echo ""