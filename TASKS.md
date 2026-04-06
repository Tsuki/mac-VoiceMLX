# Tasks: VoiceMLX Desktop Implementation

## How to Read

- 每任务可独立完成
- `Verify` 列是验收条件
- `Files` 列是预计修改文件

---

## Phase 1: Foundation

- [x] **T-1.1**: 创建项目目录结构
  - Acceptance: `voicemlx/{ui,core,worker,utils}/__init__.py` 存在
  - Verify: `find . -name "__init__.py" | wc -l` → 5
  - Files: 新建 5 个 `__init__.py`

- [x] **T-1.2**: 配置 pyproject.toml
  - Acceptance: 包含所有依赖（pyside6, mlx, mlx-lm, soundfile, numpy, huggingface-hub, sentencepiece, briefcase）
  - Verify: `pip install -e .` 成功
  - Files: `pyproject.toml`

- [x] **T-1.3**: 实现 main.py 入口
  - Acceptance: `python -m voicemlx` 启动 QApplication 不报错
  - Verify: 应用窗口显示（空窗口即可）
  - Files: `voicemlx/main.py`

---

## Phase 2: Core Modules

- [x] **T-2.1**: 实现 `core/exceptions.py`
  - Acceptance: 定义 `VoiceMLXError`, `ModelDownloadError`, `AudioProcessingError`
  - Verify: pytest 能 import
  - Files: `voicemlx/core/exceptions.py`

- [x] **T-2.2**: 实现 `core/model_hub.py`
  - Acceptance: `ModelHub` 支持 download/is_available/get_path/cache_dir
  - Verify: pytest tests/core/test_model_hub.py 通过
  - Files: `voicemlx/core/model_hub.py`

- [x] **T-2.3**: 实现 `core/audio_processor.py`
  - Acceptance: `AudioProcessor` 支持 validate_file/preprocess
  - Verify: pytest tests/core/test_audio_processor.py 通过
  - Files: `voicemlx/core/audio_processor.py`

- [x] **T-2.4**: 实现 `core/asr_engine.py`
  - Acceptance: `ASREngine` 支持 load/transcribe/unload，mock 模式可运行
  - Verify: pytest tests/core/test_asr_engine.py 通过（mock）
  - Files: `voicemlx/core/asr_engine.py`

---

## Phase 3: Worker

- [x] **T-3.1**: 实现 `worker/transcription_worker.py`
  - Acceptance: `TranscriptionWorker` 是 QThread，有 progress_changed/transcriptionFinished 信号
  - Verify: QTestCase 能实例化并发送信号
  - Files: `voicemlx/worker/transcription_worker.py`

---

## Phase 4: UI

- [x] **T-4.1**: 实现 `ui/styles.py`
  - Acceptance: 定义颜色/字体常量（macOS #007AFF 等）
  - Verify: import 成功
  - Files: `voicemlx/ui/styles.py`

- [x] **T-4.2**: 实现 `ui/main_window.py`
  - Acceptance: QMainWindow 包含 Sidebar + 内容区布局
  - Verify: 显示主窗口，无崩溃
  - Files: `voicemlx/ui/main_window.py`

- [x] **T-4.3**: 实现 `ui/sidebar.py`
  - Acceptance: 模型选择 RadioButton、下载进度条、存储信息、语言选择 ComboBox
  - Verify: 所有组件可见，状态切换生效
  - Files: `voicemlx/ui/sidebar.py`

- [x] **T-4.4**: 实现 `ui/drop_zone.py`
  - Acceptance: QFrame 支持拖放，显示文件信息
  - Verify: 拖放 WAV/M4A 显示文件信息，拖放无效格式显示错误
  - Files: `voicemlx/ui/drop_zone.py`

- [x] **T-4.5**: 实现 `ui/result_view.py`
  - Acceptance: QTextEdit + 文件信息 Label + 操作按钮
  - Verify: 复制/保存 TXT/JSON 按钮功能正常
  - Files: `voicemlx/ui/result_view.py`

---

## Phase 5: Integration

- [x] **T-5.1**: 实现 `utils/settings.py`
  - Acceptance: QSettings 读写 selected_model/selected_language/recent_files
  - Verify: 重启后设置恢复
  - Files: `voicemlx/utils/settings.py`

- [x] **T-5.2**: 连接 Sidebar → DropZone → ResultView 信号槽
  - Acceptance: 模型选择触发加载，文件拖放触发转录，结果显示
  - Verify: 完整流程可运行（无需实际模型）
  - Files: `voicemlx/ui/main_window.py`, `voicemlx/worker/transcription_worker.py`

- [x] **T-5.3**: 实现错误处理与用户提示
  - Acceptance: E001-E005 错误码显示友好提示
  - Verify: 触发各错误场景，验证提示正确
  - Files: `voicemlx/core/` 模块修改

---

## Phase 6: Packaging

- [x] **T-6.1**: 配置 Briefcase (macOS)
  - Acceptance: `briefcase dev` 本地运行，`briefcase build` 产生 .app
  - Verify: .app 文件存在于 build/ 目录
  - Files: `pyproject.toml` (briefcase 配置节)

---

## Completion Criteria

所有 T-1.x → T-5.x 完成，且：
- pytest tests/ 通过率 > 80%（core 模块）
- `briefcase dev` 无报错启动
- PRD AC-FUNC-02 粤语转录测试（手动）
