# VoiceMLX

本地离线语音转录 HTTP API 服务，为 macOS Apple Silicon 设计。

## 系统要求

- macOS 14.0 (Sonoma) 及以上
- Apple Silicon (M1/M2/M3/M4)
- 16GB 内存（推荐）/ 8GB 内存（轻量版）

## 支持的模型

| 模型 | 内存占用 | 适用场景 |
|------|----------|----------|
| Qwen3-ASR 0.6B | ~2GB | 8GB Mac / 快速原型 |
| Qwen3-ASR 1.7B | ~12GB | 16GB Mac / 生产环境 |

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
# 启动服务器（默认 0.0.0.0:8080）
uv run python -m voicemlx.server

# 指定模型和端口
uv run python -m voicemlx.server --model qwen3-asr-1.7b --port 9000
```

首次启动后需先调用 `POST /startup` 加载模型。

## API 端点

| 方法 | 路径 | 说明 |
|------|------|------|
| `GET` | `/health` | 健康检查 |
| `GET` | `/models` | 列出可用模型及缓存状态 |
| `POST` | `/startup` | 加载/切换模型 |
| `POST` | `/transcribe` | 上传音频文件转录 |
| `POST` | `/transcribe/url` | 传入音频 URL 转录 |
| `POST` | `/unload` | 卸载模型释放内存 |

## curl 完整流程

```bash
# 1. 启动服务器
uv run python -m voicemlx.server

# 2. 加载模型（首次调用任意端点前必须先调用）
curl -X POST http://localhost:8080/startup

# 3. 健康检查
curl http://localhost:8080/health

# 4. 转录本地文件
# language: auto / yue / zh / en / ja / ko
# output_format: txt / srt / vtt / json
curl -X POST http://localhost:8080/transcribe \
  -F "file=@audio.wav" \
  -F "language=auto" \
  -F "output_format=txt"

# 5. 指定语言为粤语，输出 SRT 字幕
curl -X POST http://localhost:8080/transcribe \
  -F "file=@recording.m4a" \
  -F "language=yue" \
  -F "output_format=srt"

# 6. 通过 URL 转录（服务器自动下载音频）
curl -X POST http://localhost:8080/transcribe/url \
  -F "url=https://example.com/audio.mp3" \
  -F "language=zh" \
  -F "output_format=json"

# 7. 列出已缓存的模型
curl http://localhost:8080/models

# 8. 卸载模型释放内存
curl -X POST http://localhost:8080/unload
```

## 响应格式

```json
{
  "text": "转录文本内容...",
  "language": "Chinese",
  "duration": 125.3,
  "processing_time": 8.4,
  "rtf": 0.067,
  "segments": [
    {"text": "第一句。", "start": 0.0, "end": 3.2},
    {"text": "第二句。", "start": 3.2, "end": 6.8}
  ]
}
```

## 项目结构

```
voicemlx/
├── server/
│   └── main.py         # FastAPI HTTP 服务器
└── core/
    ├── asr_engine.py   # MLX 推理引擎 + SRT 智能切分
    ├── model_hub.py    # 模型下载与缓存管理
    └── exceptions.py   # 异常定义
```

## 技术栈

- **推理**: Apple MLX + mlx-audio + Qwen3-ASR
- **HTTP**: FastAPI + Uvicorn
- **音频**: soundfile + numpy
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
