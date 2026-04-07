# Spec: SRT 句子智能切分增强

## Objective

增强现有 `_merge_srt_by_sentence` 函数，实现**语义边界识别** + **时间戳精确重映射**。

**问题现状：**
- 当前实现仅合并相邻 chunk，不重新分配时间戳
- 超长句子（>6秒）被强制截断，语义不完整
- 时间戳按原 chunk 边界分配，不考虑实际文字长度

**目标：**
- 按标点符号（。！？；\?!;）和逗号（，）、顿号（、）智能切分
- 时间戳按字数比例重新分配，保证语速均匀（约 3-5 字/秒）
- 单条字幕约束：≤20 字，持续时间 1-7 秒

## Tech Stack

- Python 3.10+
- 仅使用标准库 `re`（不做额外依赖）
- 位于 `src/voicemlx/core/asr_engine.py`

## 实现方案

### 1. 时间戳解析/格式化（已存在）
```python
def _timestr_to_ms(t: str) -> int: ...
def _ms_to_timestr(ms: int) -> str: ...
```

### 2. 新增函数

```python
def _split_text_by_sentence(text: str, max_chars: int = 20) -> list[str]:
    """按标点和字数限制切分文本为句子列表"""
    # 1. 先按句末标点（。！？；\?!;）切分
    # 2. 超长句子按逗号/顿号二次切分
    # 3. 仍超长则按字数强制切分（保留语义完整性）
```

```python
def _redistribute_timestamps(
    start_ms: int,
    end_ms: int,
    segments: list[str],
    min_duration: int = 1000,
    max_duration: int = 7000,
) -> list[tuple[int, int]]:
    """按字数比例重新分配时间戳"""
    # 按字数比例计算每段时长
    # 约束：1秒 ≤ 单条 ≤ 7秒
    # 最后一条吃掉剩余时间
```

```python
def _enhance_srt_sentence_split(srt_content: str) -> str:
    """SRT 智能句子切分主函数"""
    # 1. 解析 SRT blocks
    # 2. 对每个 block 的文本进行句子切分
    # 3. 重新分配时间戳
    # 4. 生成新 SRT
```

### 3. 约束条件

| 约束 | 值 |
|------|-----|
| 单条字幕最大字数 | 20 字 |
| 单条字幕最短时长 | 1000 ms |
| 单条字幕最长时长 | 7000 ms |
| 句子结束标点 | 。！？；\?!; |
| 意群分隔符（不切断） | ，、 |

### 4. 句子切分优先级

```
原始文本
  │
  ▼
按「。！？；\?!;」切分 ──→ 句子A / 句子B / 句子C
  │
  ├── 每句 ≤20字？ ──→ ✅ 直接使用
  │
  └── 每句 >20字？ ──→ 按「，、」二次切分
        │
        ├── 每段 ≤20字？ ──→ ✅ 直接使用
        │
        └── 每段 >20字？ ──→ 按字数强制切分（保留语义）
```

### 5. 时间戳重分配算法

```python
def _redistribute_timestamps(start_ms, end_ms, segments):
    total_chars = sum(len(s) for s in segments)
    total_duration = end_ms - start_ms
    char_time = total_duration / total_chars  # 每字时长

    result = []
    current = start_ms
    for i, seg in enumerate(segments):
        duration = len(seg) * char_time
        duration = max(1000, min(7000, duration))  # 约束

        if i == len(segments) - 1:
            end = end_ms  # 最后一条吃掉剩余
        else:
            end = current + duration

        result.append((current, end))
        current = end

    return result
```

## 测试用例

```python
# 输入
"当前最大的问题是AI并没有创造新的需求啊它只是在极度压缩完成存量工作所需的人力成本"

# 期望输出（按标点+字数切分）
[
    "当前最大的问题是AI并没有创造新的需求啊",
    "它只是在极度压缩完成存量工作所需的人力成本"
]
```

```python
# 时间戳重分配验证
start, end = 0, 7200  # 7.2秒
segments = ["当前最大的问题是", "AI并没有创造新的需求啊", "它只是在极度压缩完成存量工作所需的人力成本"]
# 字数: 10 + 11 + 20 = 41
# 每字: 7200/41 ≈ 175.6ms
# 结果应为约 [1756ms, 3685ms, 7200ms]
```

## 集成方式

在 `asr_engine.py` 的 `transcribe()` 方法中：
```python
if output_format == "srt" and result.segments:
    # 旧逻辑
    # output["srt"] = _merge_srt_by_sentence(raw_srt)

    # 新逻辑
    output["srt"] = _enhance_srt_sentence_split(raw_srt)
    output["text"] = output["srt"]
```

## Success Criteria

| ID | 条件 | 验证 |
|----|------|------|
| SC-01 | 标点边界切分正确 | 「。」后不粘连 |
| SC-02 | 超长句按意群切断 | 逗号处可切分 |
| SC-03 | 时间戳单调递增 | 无重叠无倒流 |
| SC-04 | 单条字幕 1-7 秒 | 验证约束 |
| SC-05 | 单条字幕 ≤20 字 | 验证约束 |
| SC-06 | 现有 `_merge_srt_by_sentence` 调用处兼容 | 单元测试通过 |

## Open Questions

| # | 问题 | 决策 |
|---|------|------|
| O1 | 是否保留旧函数 `_merge_srt_by_sentence` 作为 fallback？ | 保留，向后兼容 |
| O2 | 是否需要「呼吸停顿」（句尾+200ms）？ | V1 先不加，保持简洁 |
| O3 | 英文/数字是否视为单独字？ | 是，按字符计数 |
