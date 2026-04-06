# Spec: VoiceMLX Desktop

## Objective

本地离线语音转录工具，面向 macOS Apple Silicon 用户，特别是粤语内容创作者和中英混合环境工作者。

**核心价值：** 隐私优先（音频不出设备）、粤语原生支持（正字保留）、Apple Silicon MLX 加速。

**成功标准：**
- 5分钟音频转录完成时间 < 80秒（1.7B模型，M2 16GB）
- 粤语正字识别准确率 > 90%
- 中英夹杂术语完整保留（Python, API, bug 等）
- UI 保持 60fps 无卡顿

## Tech Stack

| Component | Technology | Version |
|-----------|------------|---------|
| UI Framework | PySide6 (Qt Fusion) | 6.6+ |
| ML Engine | Apple MLX | 0.18+ |
| LLM Loading | mlx-lm | 0.19+ |
| Audio Processing | soundfile + numpy | 0.12+ / 1.26+ |
| Model Download | huggingface-hub | 0.20+ |
| Tokenizer | sentencepiece | 0.2+ |
| Packaging | Briefcase | — |
| Python | CPython | 3.10+ |

**约束：**
- 仅 macOS 14+ Apple Silicon (ARM64)
- 仅 GPTQ 4-bit 量化模型
- 仅文件转录（无实时流式）

## Commands

```bash
# 开发模式运行
python -m voicemlx

# 使用 Briefcase 本地打包
briefcase dev
briefcase build
briefcase package

# 运行测试（待实现）
pytest tests/
```

## Project Structure

```
voicemlx/
├── __init__.py
├── main.py                    # 应用入口，QApplication 创建
├── ui/
│   ├── __init__.py
│   ├── main_window.py         # 主窗口 (QMainWindow)
│   ├── sidebar.py             # 侧边栏：模型选择/下载/存储
│   ├── drop_zone.py           # 拖放区域
│   ├── result_view.py         # 转录结果展示
│   └── styles.py              # Qt Fusion 样式常量
├── core/
│   ├── __init__.py
│   ├── model_hub.py           # 模型下载/缓存管理
│   ├── asr_engine.py          # MLX ASR 推理引擎
│   └── audio_processor.py     # 音频预处理
├── worker/
│   ├── __init__.py
│   └── transcription_worker.py  # QThread 后台转录
└── utils/
    ├── __init__.py
    └── settings.py            # QSettings 用户偏好
```

**关键设计决策：**
- `core/` 模块不含 Qt 依赖，可独立测试
- `worker/` 封装 QThread，与 UI 解耦
- `ui/` 仅处理展示逻辑

## Code Style

**命名规范：**
- 类名：`PascalCase`（如 `ModelHub`）
- 函数/变量：`snake_case`（如 `download_model`）
- 常量：`UPPER_SNAKE_CASE`（如 `MAX_AUDIO_DURATION`）
- 信号槽：`snake_case` + `Signal` 后缀

**类型标注：**
```python
from typing import Optional, Callable
from PySide6.QtCore import Signal, QObject

class ModelHub(QObject):
    download_progress = Signal(int, int)  # (bytes_received, total_bytes)

    def download(
        self,
        model_key: str,
        progress_cb: Optional[Callable[[int, int], None]] = None
    ) -> bool:
        ...
```

**错误处理：**
```python
class VoiceMLXError(Exception):
    """基础异常"""
    pass

class ModelDownloadError(VoiceMLXError):
    """模型下载失败"""
    pass

class AudioProcessingError(VoiceMLXError):
    """音频处理失败"""
    pass
```

## Testing Strategy

**分层策略：**
- `core/` 模块：单元测试（pytest，不依赖 Qt）
- `worker/` 模块：集成测试（QTestCase）
- `ui/` 模块：手动验收

**初始测试范围：**
```
tests/
├── core/
│   ├── test_model_hub.py      # 下载逻辑验证
│   ├── test_audio_processor.py
│   └── test_asr_engine.py     # mock MLX
└── worker/
    └── test_transcription_worker.py
```

**覆盖率目标：** core 模块 > 80%

## Boundaries

**Always:**
- 所有 MLX 调用在后台线程执行
- 模型路径使用 `Path` 而非字符串
- 音频处理前验证文件格式和大小
- UI 状态变更通过信号槽

**Ask first:**
- 添加新依赖（修改 pyproject.toml）
- 修改缓存目录位置
- 添加新的音频格式支持

**Never:**
- 在主线程执行 MLX 推理
- 硬编码模型 repo ID
- 将音频数据写入临时文件（用内存/mktemp）
- 在非 Apple Silicon 平台运行

## Success Criteria

| ID | 条件 | 验证方法 |
|----|------|----------|
| SC-01 | 应用启动 < 3s | time.sleep(3) 后 UI 可交互 |
| SC-02 | 模型下载显示速度/MB-s | 观察进度条更新 |
| SC-03 | 0.6B 模型加载 < 5s | 日志时间戳验证 |
| SC-04 | 1.7B 模型加载 < 10s | 日志时间戳验证 |
| SC-05 | 5分钟音频转录 < 80s | 计时验证 |
| SC-06 | 粤语正字保留 | 「呢個/係/喺/冇/邊度」输出验证 |
| SC-07 | 中英术语保留 | "Python"/"API"/"bug" 不被转换 |
| SC-08 | 转录过程 UI 不卡顿 | 进度条动画流畅 |
| SC-09 | 取消操作立即释放模型 | 内存监控 |
| SC-10 | 崩溃后设置恢复 | 重启后检查 QSettings |

## Open Questions

| # | 问题 | 决策 |
|---|------|------|
| O1 | 是否需要提供"提示词增强"功能（FR-CANT-03）？ | PRD V1 暂不实现，V2 规划 |
| O2 | 是否支持批量文件处理？ | PRD V1 不支持，V2 规划 |
| O3 | 国内镜像 hf-mirror.com 是否需要内置支持？ | 文档说明即可，不硬编码 |
