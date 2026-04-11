# VoiceMLX

本地离线语音转录 HTTP API 服务，为 macOS Apple Silicon 设计。

## 系统要求

- macOS 14.0 (Sonoma) 及以上
- Apple Silicon (M1/M2/M3/M4)
- 16GB 内存（推荐）/ 8GB 内存（轻量版）

## 支持的模型

| 模型 | 内存占用 | 适用场景 |
|------|----------|----------|
| Qwen3-ASR 1.7B | ~12GB | 16GB Mac / 生产环境 |
| Qwen3-ASR 0.6B | ~2GB | 8GB Mac / 快速原型 |
| Qwen3-Aligner 0.6B | ~2GB | 精準句子時間戳（自动启用） |

> Aligner 固定为 0.6B。当 `output_format` 为 `srt` 或 `json` 时，Alignment 自动触发。

## 支持的音频格式

WAV, M4A, MP3, FLAC, OGG

## 安装

```bash
# 安装 uv（如果没有）
curl -LsSf https://astral.sh/uv/install.sh | sh

# 安装依赖
uv sync
```

## 启动服务

```bash
# 启动服务器（默认 0.0.0.0:8080，ASR 默认 1.7B）
uv run python -m voicemlx.server

# 指定模型
uv run python -m voicemlx.server --asr-model qwen3-asr-0.6b
```

## API 端点

| 方法 | 路径 | 说明 |
|------|------|------|
| `GET` | `/health` | 健康检查 + 模型加载状态 |
| `GET` | `/models` | 列出可用模型及缓存状态 |
| `POST` | `/download/{model_key}` | 下载模型到本地缓存 |
| `POST` | `/transcribe` | 上传音频文件转录 |
| `POST` | `/unload` | 卸载模型释放内存 |

## curl 完整流程

```bash
# 1. 启动服务器
uv run python -m voicemlx.server

# 2. 下载模型（首次使用前必须先下载）
curl -X POST http://localhost:8080/download/qwen3-asr-1.7b
curl -X POST http://localhost:8080/download/qwen3-aligner-0.6b

# 3. 健康检查
curl http://localhost:8080/health

# 4. 查看可用模型
curl http://localhost:8080/models

# 5. 转录本地文件（纯文字）
# language: auto / yue / zh / en
# output_format: txt / srt / json
curl -X POST http://localhost:8080/transcribe \
  -F "file=@audio.wav" \
  -F "language=auto" \
  -F "output_format=txt"

# 6. 粤语转录，输出 SRT 字幕（自动启用 sentence-level alignment）
curl -X POST http://localhost:8080/transcribe \
  -F "file=@recording.m4a" \
  -F "language=yue" \
  -F "output_format=srt"

# 7. JSON 输出（包含句子级时间戳）
curl -X POST http://localhost:8080/transcribe \
  -F "file=@audio.wav" \
  -F "language=zh" \
  -F "output_format=json"

# 8. 卸载模型释放内存
curl -X POST http://localhost:8080/unload
```

## 响应格式

```json
{
  "text": "说这家车厂要做F一同款动力单元，\n一下又传那家车厂要收购F一车队...",
  "language": "Chinese",
  "duration": 30.0,
  "processing_time": 2.8,
  "rtf": 0.093,
  "segments": [
    {"text": "说这家车厂要做F一同款动力单元，", "start": 0.13, "end": 5.42},
    {"text": "一下又传那家车厂要收购F一车队，", "start": 5.58, "end": 10.21}
  ]
}
```

> `segments` 在 `txt` 格式时为 ASR 原始 word-level 时间戳；在 `srt` / `json` 时为 Aligner sentence-level 精準时间戳。

## 项目结构

```
voicemlx/
├── server/
│   └── main.py         # FastAPI HTTP 服务器
└── core/
    ├── asr_engine.py      # MLX ASR 推理引擎 + SRT 生成
    ├── aligner_engine.py  # MLX Forced Alignment 引擎
    ├── model_hub.py       # 模型下载与缓存管理
    └── exceptions.py      # 异常定义
```

## 技术栈

- **推理**: Apple MLX + mlx-audio + Qwen3-ASR + Qwen3-ForcedAligner
- **HTTP**: FastAPI + Uvicorn
- **音频**: soundfile
- **模型管理**: huggingface-hub

## 限制

- 仅支持 Apple Silicon (ARM64)
- 单文件转录最长 30 分钟
- 无内置认证，需自行处理

## 许可证

开源项目

## 致谢

- [Qwen3-ASR](https://huggingface.co/Qwen/Qwen3-ASR-1.7B) - 由 Qwen 团队开发
- [MLX](https://github.com/ml-explore/mlx) - Apple 机器学习框架
- [MLX Community](https://huggingface.co/mlx-community) - 社区量化模型
