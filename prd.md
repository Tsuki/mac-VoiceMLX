Kimi: 基于 **4D Domain Learning + TIL-C** 框架，以下是 **VoiceMLX Desktop** 的完整 PRD 文档（Phase 3 Documentation），可直接作为 Kimi Code Agent 开发验收依据。

---

```yaml
document_meta:
  title: "VoiceMLX Desktop PRD"
  version: "1.0.0"
  date: "2026-04-07"
  accession_code: "PRD-VOICEMLX-01"
  status: "Phase 3 - Documentation"
  owner: "Voice Team"
  
  tech_stack:
    frontend: "PySide6 6.6+ (Qt Fusion)"
    backend: "Apple MLX + Qwen3-ASR"
    language: "Python 3.10+"
    packaging: "Briefcase (macOS .app)"
    
  constraints:
    - "仅 macOS 14+ Apple Silicon (MLX 架构限制)"
    - "仅 GPTQ 4-bit 量化（AWQ 社区不可用）"
    - "仅文件转录（无实时流式）"
```

## 1. 产品定位 (Product Positioning)

| 属性 | 定义 |
|------|------|
| **目标用户** | 需要本地离线语音转录的 macOS 用户，特别是粤语内容创作者和中英混合环境工作者 |
| **核心价值** | 隐私优先（音频不出设备）、粤语原生支持、中英夹杂优化、Apple Silicon 加速 |
| **差异化** | 对比 Apple Speech：支持自动语言检测；对比云端 API：完全离线 |
| **商业模式** | 开源免费，模型文件社区托管 |

## 2. 功能需求 (Functional Requirements)

### 2.1 模型管理模块 (FR-MODEL)

**FR-MODEL-01**: 模型仓库配置
```yaml
available_models:
  - key: "qwen3-asr-0.6b-4bit"
    repo: "mlx-community/Qwen3-ASR-0.6B-4bit"
    size_mb: 400
    ram_gb: 6
    target: "8GB Mac / 快速原型"
    format: "GPTQ-4bit"
    
  - key: "qwen3-asr-1.7b-4bit"
    repo: "mlx-community/Qwen3-ASR-1.7B-4bit"  # [CONFIRMED: 社区可用]
    size_mb: 1000
    ram_gb: 12
    target: "16GB Mac / 生产环境"
    format: "GPTQ-4bit"
    default: true
```

**FR-MODEL-02**: 模型生命周期管理
1. **下载**: 首次启动时从 HuggingFace `mlx-community` 下载 Safetensors 格式模型
2. **缓存**: 存储于 `~/Library/Application Support/VoiceMLX/models/{model_key}/`
3. **加载**: 使用 `mlx_lm.load()` 加载到统一内存（Apple Silicon GPU）
4. **卸载**: 切换模型时调用 `mx.clear_cache()` 释放内存
5. **删除**: UI 提供删除按钮释放磁盘空间

**FR-MODEL-03**: 下载体验
- 显示实时下载速度 (MB/s) 和剩余时间
- 支持断点续传（`huggingface_hub` 原生支持）
- 下载失败时自动重试 3 次，超时 30 秒
- 仅下载必要文件：`*.safetensors`, `*.json`, `tokenizer*`（排除 `*.bin` 原始格式）

### 2.2 音频处理模块 (FR-AUDIO)

**FR-AUDIO-01**: 输入支持
| 格式 | 支持状态 | 处理方式 |
|------|---------|----------|
| WAV | ✅ 原生 | 直接读取 |
| M4A | ✅ 支持 | SoundFile 解码 |
| MP3 | ✅ 支持 | SoundFile 解码 |
| FLAC | ✅ 支持 | SoundFile 解码 |
| OGG | ✅ 支持 | SoundFile 解码 |

**FR-AUDIO-02**: 预处理流程
1. **格式验证**: 检查文件头 Magic Number，拒绝损坏文件
2. **重采样**: 自动转换为 16kHz 单声道（模型输入要求）
3. **时长检查**: 单文件上限 2 小时，超过时显示警告（内存风险）
4. **大小限制**: 500MB 上限，超过时提示压缩

**FR-AUDIO-03**: 交互方式
- **拖拽**: 支持文件拖放到主窗口任意区域
- **选择**: 点击打开文件浏览器，默认目录 `~/Downloads`
- **最近文件**: 记录最近 5 个转录文件路径（本地 SQLite）

### 2.3 转录引擎模块 (FR-ASR)

**FR-ASR-01**: 语言选择配置
```yaml
language_options:
  - label: "自动检测"
    value: "auto"
    default: true
    
  - label: "粤语 (香港/广东)"
    value: "yue"
    note: "强制粤语正字输出，保留「係/喺」"
    
  - label: "中文普通话"
    value: "zh"
    
  - label: "English"
    value: "en"
    
  - label: "日本語"
    value: "ja"
    
  - label: "한국어"
    value: "ko"
```

**FR-ASR-02**: 粤语优化需求（关键差异化）
- **正字保留**: 必须输出「呢個」「係」「喺」「冇」「邊度」等粤语正字
- **禁止转换**: 不得将粤语转换为普通话（如禁止「呢個」→「这个」）
- **语气词**: 正确处理「嘅」「啫」「啰」「㗎」等语气助词

**FR-ASR-03**: 中英夹杂优化
- **术语保护**: 英文技术术语保留原样（Python, API, server, bug）
- **数字格式**: 根据上下文智能选择「一二三」或「123」
- **切换检测**: 自动识别中英切换点，无需手动分隔

**FR-ASR-04**: 性能要求
- **后台线程**: 转录必须在非 UI 线程执行，防止界面卡顿
- **进度反馈**: 提供无限滚动进度条（indeterminate），因 MLX 流式输出不支持百分比
- **取消操作**: 转录过程中可随时中断，立即释放模型占用

### 2.4 结果处理模块 (FR-RESULT)

**FR-RESULT-01**: 文本展示
- 使用 `QTextEdit` 可编辑区域，支持用户事后修正
- 显示检测语言标签（如 `[Detected: yue (粤语)]`）
- 显示音频时长和转录耗时（计算 RTF 实时率）

**FR-RESULT-02**: 导出功能
1. **复制**: 一键复制到系统剪贴板（`QClipboard`）
2. **保存 TXT**: 纯文本，UTF-8 编码，LF 换行
3. **保存 JSON**: 结构化数据包含：
   ```json
   {
     "text": "转录文本",
     "language": "yue",
     "duration": 120.5,
     "processing_time": 30.2,
     "rtf": 0.25,
     "model": "qwen3-asr-1.7b-4bit"
   }
   ```

## 3. 非功能需求 (Non-Functional Requirements)

### 3.1 性能规范 (NFR-PERF)

| 场景 | 0.6B 模型 | 1.7B 模型 | 测试方法 |
|------|-----------|-----------|----------|
| **冷启动** | < 3s | < 8s | 从点击图标到 UI 可交互 |
| **模型加载** | < 5s | < 10s | 从点击"加载"到可转录 |
| **转录速度** | 8x 实时 | 4x 实时 | 5 分钟音频处理时间 |
| **内存占用** | < 2GB | < 12GB | Activity Monitor 验证 |
| **磁盘占用** | 400MB | 1GB | 模型缓存目录大小 |

**NFR-PERF-01**: UI 响应
- 所有按钮点击响应延迟 < 100ms
- 拖拽文件后 500ms 内显示文件信息
- 转录过程中 UI 保持 60fps（使用 `QThread` 分离）

### 3.2 可靠性 (NFR-RELI)

**NFR-RELI-01**: 模型完整性校验
- 下载后验证 `config.json` 存在
- 可选：校验 Safetensors 文件哈希（防范下载损坏）

**NFR-RELI-02**: 优雅降级
- 加载 1.7B 模型时内存不足（`MemoryError`）：自动提示切换至 0.6B
- 转录失败时保留已输出部分（流式结果）

**NFR-RELI-03**: 状态恢复
- 应用崩溃后重启，恢复上次选择的模型和语言设置

### 3.3 兼容性 (NFR-COMP)

- **OS**: macOS 14.0 (Sonoma) 及以上
- **架构**: ARM64 (Apple Silicon M1/M2/M3/M4)
- **x86_64**: ❌ 明确不支持（MLX 无 Intel 支持）

### 3.4 安全与隐私 (NFR-SEC)

**NFR-SEC-01**: 数据处理
- 音频文件处理全程在本地，禁止上传至任何服务器
- 临时文件（如格式转换缓存）存储于内存或加密临时目录（`mkstemp`）

**NFR-SEC-02**: 权限管理
- 仅请求必要权限：麦克风（V2 版本）、文件读取（通过系统文件选择器）

## 4. UI/UX 设计规范 (Design Specification)

### 4.1 布局结构

```
+------------------+---------------------------+
|  Sidebar (250px) |     Main Content Area     |
|                  |                           |
|  [模型选择]       |  +---------------------+  |
|  ○ 0.6B 轻量     |  |   拖放区域 (虚线框)   |  |
|  ● 1.7B 标准 ★   |  |                     |  |
|                  |  |  拖放音频文件至此    |  |
|  [下载进度]       |  |  或点击选择          |  |
|  ████████ 85%    |  +---------------------+  |
|                  |                           |
|  [存储信息]       |  文件: interview.m4a      |
|  已用 1.2GB      |  时长: 05:23              |
|                  |                           |
|  [语言选择]       |  语言: [粤语 ▼]           |
|  [Auto ▼]        |                           |
|                  |  [开始转录]               |
|                  |                           |
+------------------+  +---------------------+  |
                   |  | 转录结果              |  |
                   |  | 呢個係我哋...        |  |
                   |  +---------------------+  |
                   |  [复制] [保存TXT/JSON]    |
                   +---------------------------+
```

### 4.2 视觉规范

```yaml
color_scheme:
  primary: "#007AFF"        # macOS 系统蓝
  success: "#34C759"        # 下载完成/成功状态
  warning: "#FF9500"        # 警告/处理中
  error: "#FF3B30"          # 错误提示
  background: "#F5F5F7"     # 窗口背景
  surface: "#FFFFFF"        # 卡片背景
  border: "#E5E5EA"         # 边框/分割线

typography:
  font_family: "SF Pro Display, -apple-system, BlinkMacSystemFont"
  sizes:
    title: 16px
    body: 13px
    caption: 11px
```

### 4.3 交互状态

**模型卡片**:
- **未下载**: 灰色边框，按钮文字"下载 (400MB)"
- **下载中**: 蓝色边框，显示进度条，按钮禁用
- **已下载未加载**: 绿色边框，按钮"加载"
- **加载中**: 橙色边框，进度条动画，文字"初始化..."
- **已加载**: 蓝色高亮边框，文字"当前使用 ✓"

**拖放区域**:
- **默认**: 2px 虚线边框 `#E5E5EA`
- **拖拽悬停**: 2px 实线边框 `#007AFF`，背景 `#F0F7FF`
- **错误格式**: 2px 实线边框 `#FF3B30`，抖动动画

## 5. 技术实现规范 (Technical Specification)

### 5.1 核心依赖

```toml
[tool.briefcase.app.voicemlx]
requires = [
    "pyside6>=6.6.0,<7.0.0",
    "mlx>=0.18.0",                    # Apple Silicon 加速
    "mlx-lm>=0.19.0",                 # 语言模型加载
    "soundfile>=0.12.0",              # 音频读取
    "numpy>=1.26.0",
    "huggingface-hub>=0.20.0",        # 模型下载
    "sentencepiece>=0.2.0"            # Tokenizer
]
```

### 5.2 关键类定义

```python
# 伪代码 - 架构规范
class ModelHub:
    """模型下载与缓存管理"""
    cache_dir: Path
    def download(model_key: str, progress_cb: Callable[[int, int], None]) -> bool
    def is_available(model_key: str) -> bool
    def get_path(model_key: str) -> Path

class ASREngine:
    """MLX 推理引擎"""
    model: nn.Module
    tokenizer: Tokenizer
    def load(model_path: Path, completion: Callable[[bool, str], None])
    def transcribe(audio_path: Path, language: str, completion: Callable[[dict, str], None])
    def unload()

class TranscriptionWorker(QThread):
    """Qt 后台线程包装"""
    progress: Signal(float)
    finished: Signal(dict, str)
    def run()
```

### 5.3 错误处理规范

| 错误代码 | 场景 | 用户提示 | 恢复动作 |
|---------|------|---------|----------|
| E001 | 模型下载网络失败 | "下载中断，点击重试" | 保留部分文件，支持断点续传 |
| E002 | 内存不足加载失败 | "内存不足，建议切换轻量版" | 自动回退到 0.6B 选项 |
| E003 | 音频格式不支持 | "不支持的音频格式：{ext}" | 提示转换为 WAV/M4A |
| E004 | 转录过程出错 | "转录中断：{detail}" | 保留已生成文本 |
| E005 | 模型文件损坏 | "模型文件损坏，请重新下载" | 删除并重新下载 |

## 6. 验收标准 (Acceptance Criteria)

### 6.1 功能验收 (AC-FUNC)

**AC-FUNC-01**: 模型下载流程
- [ ] 首次启动显示"标准版 1.7B"为推荐选项（蓝色边框）
- [ ] 点击下载后 5 秒内开始显示速度（MB/s）
- [ ] 下载 1.7B 模型（1GB）在 5 分钟內完成（假设 5MB/s 网速）
- [ ] 下载过程中可点击取消，取消后删除部分文件

**AC-FUNC-02**: 粤语转录准确性（关键验收）
- **输入音频**: "呢個係我嘅手機，喺邊度可以 charge？"
- **预期输出**: 必须包含「呢個」「係」「嘅」「喺」「邊度」
- **禁止输出**: 「这个」「是」「的」「在」「哪里」
- **准确率**: > 90%（10 句测试音频中 9 句正字正确）

**AC-FUNC-03**: 中英夹杂识别
- **输入音频**: "帮我 check 下这个 Python module 有冇 bug"
- **预期输出**: "帮我 check 下这个 Python module 有冇 bug"
- **要求**: "check", "Python", "module", "bug" 必须完整保留英文，不得翻译或转写

**AC-FUNC-04**: 文件格式支持
- [ ] 成功转录 30s 测试音频：WAV, M4A, MP3, FLAC 各一次
- [ ] 不支持的格式（如 WMA）显示友好提示："请转换为 MP3 或 M4A 格式"

### 6.2 性能验收 (AC-PERF)

**AC-PERF-01**: M2 Mac (16GB) 测试
- [ ] 应用启动时间 < 3 秒（从点击到窗口显示）
- [ ] 加载 1.7B 模型后内存占用 10-12GB（Activity Monitor）
- [ ] 转录 5 分钟音频耗时 < 80 秒（4x 实时）
- [ ] 转录过程中 UI 无卡顿（进度条动画流畅）

**AC-PERF-02**: M1 Mac (8GB) 测试
- [ ] 仅显示 0.6B 模型选项（或加载 1.7B 时提示内存风险）
- [ ] 0.6B 模型加载后内存占用 < 3GB
- [ ] 转录速度 > 2x 实时

### 6.3 稳定性验收 (AC-STAB)

**AC-STAB-01**: 异常恢复
- [ ] 加载模型过程中强制退出（Cmd+Q），重启后可正常恢复
- [ ] 转录过程中删除源音频文件，应用优雅报错不崩溃
- [ ] 连续转录 10 个文件，无内存泄漏（最终内存与首次转录后相当）

## 7. 风险与限制 (Risks & Constraints)

### 7.1 技术风险

| ID | 风险 | 概率 | 缓解措施 |
|----|------|------|----------|
| R01 | `mlx-community/Qwen3-ASR` 更新导致 API 变更 | 中 | 锁定依赖版本 `mlx-lm>=0.19.0,<0.20.0` |
| R02 | 3B 模型无社区 4-bit 版本，需自行转换 | 高 | V1 版本仅支持 0.6B/1.7B，3B 移至 V2 |
| R03 | 粤语特定词汇识别率未达 90% | 中 | 提供"提示词增强"功能（如输入上下文） |
| R04 | HuggingFace 国内访问受限 | 高 | 文档说明使用 `hf-mirror.com` 镜像 |

### 7.2 明确限制（非功能）

1. **无实时流式**: 仅支持完整文件转录，不支持麦克风实时输入
2. **无 AWQ**: 仅支持 GPTQ 4-bit（社区限制）
3. **无 Intel 支持**: 仅 Apple Silicon（M1/M2/M3/M4）
4. **无批量处理**: V1 版本仅单文件，批量功能 V2 规划

## 8. 附录

### 8.1 术语表

| 术语 | 解释 |
|------|------|
| **MLX** | Apple Machine Learning framework，专为 Apple Silicon 优化的深度学习框架 |
| **GPTQ** | 4-bit 权重量化技术，Uniform quantization，适合 MLX |
| **RTF** | Real-Time Factor，实时率，处理时间/音频时长，<1 表示快于实时 |
| **Code-Switching** | 语码转换，同一句话中切换多种语言（如中英夹杂） |
| **Safetensors** | HuggingFace 安全模型格式，替代 pickle 的 pt/bin |

### 8.2 参考链接

- Qwen3-ASR: https://huggingface.co/Qwen/Qwen3-ASR-1.7B
- MLX Community: https://huggingface.co/mlx-community
- PySide6 Docs: https://doc.qt.io/qtforpython-6/
- Briefcase: https://briefcase.readthedocs.io/

---

**Accession Code**: PRD-VOICEMLX-01  

