# Plan: VoiceMLX Desktop Implementation

## Phase 1: Foundation (核心依赖与结构)

### 1.1 项目脚手架
```
voicemlx/
├── __init__.py
├── main.py
├── ui/
│   ├── __init__.py
│   ├── main_window.py
│   ├── sidebar.py
│   ├── drop_zone.py
│   ├── result_view.py
│   └── styles.py
├── core/
│   ├── __init__.py
│   ├── model_hub.py
│   ├── asr_engine.py
│   └── audio_processor.py
├── worker/
│   ├── __init__.py
│   └── transcription_worker.py
└── utils/
    ├── __init__.py
    └── settings.py
```

**验证：** `python -c "import voicemlx"` 无报错

### 1.2 依赖配置 (pyproject.toml)
- pyside6 >= 6.6.0
- mlx >= 0.18.0
- mlx-lm >= 0.19.0
- soundfile >= 0.12.0
- numpy >= 1.26.0
- huggingface-hub >= 0.20.0
- sentencepiece >= 0.2.0
- briefcase >= 0.3.0

**验证：** `pip install -e .` 成功

---

## Phase 2: Core Modules (核心业务逻辑，无 Qt 依赖)

### 2.1 ModelHub (模型下载管理)
**功能：**
- 配置 `available_models` 字典（0.6B / 1.7B）
- `download(model_key, progress_cb)` → bool
- `is_available(model_key)` → bool
- `get_path(model_key)` → Path
- `get_cache_dir()` → Path
- 缓存路径：`~/Library/Application Support/VoiceMLX/models/`

**验证：** pytest tests/core/test_model_hub.py

### 2.2 AudioProcessor (音频预处理)
**功能：**
- `validate_file(path)` → (is_valid, error_msg)
- `preprocess(path)` → np.ndarray (16kHz mono)
- 支持格式：WAV, M4A, MP3, FLAC, OGG
- 拒绝：Magic Number 不匹配、> 500MB、> 2小时

**验证：** pytest tests/core/test_audio_processor.py

### 2.3 ASREngine (MLX 推理引擎)
**功能：**
- `load(model_path, completion_cb)`
- `transcribe(audio_np, language, completion_cb)`
- `unload()` → mx.clear_cache()
- 语言选项：auto, yue, zh, en, ja, ko

**注意：** 仅封装接口，MLX 调用在 worker 线程

**验证：** mock 测试（无实际 MLX 硬件）

---

## Phase 3: Worker (Qt 后台线程)

### 3.1 TranscriptionWorker (QThread)
**信号：**
- `progress_changed(str)` — 状态文本
- `transcriptionFinished(dict)` — 结果或错误

**流程：**
1. 加载模型（emit progress）
2. 预处理音频
3. 执行转录（流式输出）
4. 发送结果

**验证：** QTestCase 集成测试

---

## Phase 4: UI (PySide6 界面)

### 4.1 MainWindow
**布局：** QHBoxLayout
- 左侧：Sidebar (250px)
- 右侧：VBoxLayout
  - DropZone
  - ResultView

### 4.2 Sidebar
**组件：**
- 模型选择 RadioButton 组
- 下载进度条
- 存储信息 Label
- 语言选择 ComboBox

**状态机：**
```
ModelState = {
    'not_downloaded': {'border': gray, 'btn': '下载 (400MB)'},
    'downloading': {'border': blue, 'progress': True, 'btn': '取消'},
    'downloaded_not_loaded': {'border': green, 'btn': '加载'},
    'loading': {'border': orange, 'progress': True, 'btn': '初始化...'},
    'loaded': {'border': blue, 'highlight': True, 'btn': '当前使用 ✓'}
}
```

### 4.3 DropZone
**组件：** QLabel + QFrame
**状态：**
- 默认：2px dashed `#E5E5EA`
- 悬停：2px solid `#007AFF` + `#F0F7FF` 背景
- 错误：2px solid `#FF3B30` + shake 动画

### 4.4 ResultView
**组件：**
- QTextEdit（可编辑）
- 文件信息 Label（时长、检测语言、RTF）
- 操作按钮：[复制] [保存TXT] [保存JSON]

---

## Phase 5: Integration

### 5.1 Settings 持久化
使用 QSettings 存储：
- `selected_model`: str
- `selected_language`: str
- `recent_files`: list[str] (最多5个)

### 5.2 错误处理
| 错误码 | 场景 | 用户提示 |
|--------|------|----------|
| E001 | 下载网络失败 | "下载中断，点击重试" |
| E002 | 内存不足 | "内存不足，建议切换轻量版" |
| E003 | 格式不支持 | "不支持的音频格式：{ext}" |
| E004 | 转录中断 | "转录中断：{detail}" |
| E005 | 模型损坏 | "模型文件损坏，请重新下载" |

---

## 风险与缓解

| Risk | Likelihood | Mitigation |
|------|------------|------------|
| mlx-community API 变更 | Medium | 锁定 mlx-lm>=0.19.0,<0.20.0 |
| 3B 模型无可用 4bit | High | V1 仅 0.6B/1.7B |
| 粤语识别率不足 | Medium | V2 提示词增强 |
| 国内 HF 访问受限 | High | 文档说明镜像 |

---

## 验收顺序

1. **Foundation** → `python -m voicemlx` 启动空窗口
2. **Core + Worker** → pytest 通过 > 80%
3. **UI** → 所有组件可见、可交互
4. **Integration** → 完整转录流程
5. **Acceptance** → PRD AC-FUNC-02 粤语准确率
