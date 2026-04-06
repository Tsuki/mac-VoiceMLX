# VoiceMLX Desktop

本地离线语音转录工具，专为 macOS Apple Silicon 设计。

## 功能特性

- **隐私优先** - 音频数据全程本地处理，不上传任何服务器
- **粤语原生支持** - 保留「呢個」「係」「喺」「冇」「邊度」等粤语正字
- **中英夹杂优化** - 英文术语（Python、API、bug 等）完整保留
- **Apple Silicon 加速** - 利用 MLX 框架发挥 GPU 统一内存优势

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

### 使用 uv（推荐）

```bash
# 安装 uv（如果没有）
curl -LsSf https://astral.sh/uv/install.sh | sh

# 克隆项目
cd macos-asr

# 安装依赖
uv sync

# 运行应用
uv run python -m voicemlx

# 或激活虚拟环境后运行
source .venv/bin/activate
python -m voicemlx
```

### 使用 pip

```bash
# 克隆项目
cd macos-asr

# 安装依赖
pip install -r requirements.txt

# 运行应用
python -m voicemlx
```

### 打包为 macOS 应用

```bash
# 安装 briefcase
uv add briefcase

# 本地开发模式
briefcase dev

# 构建 macOS 应用
briefcase build
```

## 项目结构

```
voicemlx/
├── main.py                    # 应用入口
├── core/                      # 核心业务逻辑（无 Qt 依赖）
│   ├── model_hub.py          # 模型下载与缓存管理
│   ├── audio_processor.py    # 音频预处理
│   ├── asr_engine.py         # MLX 推理引擎
│   └── exceptions.py         # 异常定义
├── ui/                        # PySide6 用户界面
│   ├── main_window.py        # 主窗口
│   ├── sidebar.py            # 侧边栏（模型/语言选择）
│   ├── drop_zone.py          # 拖放区域
│   ├── result_view.py        # 转录结果
│   └── styles.py             # 样式常量
├── worker/                    # Qt 后台线程
│   └── transcription_worker.py
└── utils/                     # 工具函数
    └── settings.py           # QSettings 用户偏好
```

## 测试

```bash
# 运行所有测试
pytest tests/ -v

# 运行核心模块测试
pytest tests/core/ -v
```

## 技术栈

- **UI**: PySide6 6.6+ (Qt Fusion)
- **推理**: Apple MLX + Qwen3-ASR
- **音频**: soundfile + numpy
- **模型管理**: huggingface-hub
- **打包**: Briefcase

## 限制

- 仅支持 Apple Silicon (ARM64)
- 仅支持 GPTQ 4-bit 量化模型
- 仅支持文件转录（无实时麦克风输入）
- 单文件转录最长 2 小时

## 许可证

开源项目

## 致谢

- [Qwen3-ASR](https://huggingface.co/Qwen/Qwen3-ASR-1.7B) - 由 Qwen 团队开发
- [MLX](https://github.com/ml-explore/mlx) - Apple 机器学习框架
- [MLX Community](https://huggingface.co/mlx-community) - 社区量化模型
