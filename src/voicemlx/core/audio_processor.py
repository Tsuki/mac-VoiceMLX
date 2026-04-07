"""VoiceMLX 音频预处理"""
import struct
import subprocess
from pathlib import Path
from typing import Tuple

import numpy as np
import soundfile as sf

from voicemlx.core.exceptions import AudioProcessingError


SUPPORTED_FORMATS = {".wav", ".m4a", ".mp3", ".flac", ".ogg"}

# Formats soundfile can handle natively
_SOUNDFILE_FORMATS = {".wav", ".flac", ".ogg"}
# Formats requiring conversion via ffmpeg
_FFMPEG_FORMATS = {".m4a", ".mp3"}

# Magic numbers for format validation
MAGIC_NUMBERS = {
    ".wav": b"RIFF",
    ".mp3": b"\xff\xfb",
    ".flac": b"fLaC",
    ".ogg": b"OggS",
}

MAX_FILE_SIZE_MB = 500
MAX_DURATION_SECONDS = 2 * 60 * 60  # 2 hours


class AudioProcessor:
    """音频预处理"""

    @staticmethod
    def validate_file(file_path: Path) -> Tuple[bool, str]:
        """
        验证音频文件

        Returns:
            (is_valid, error_message)
        """
        if not file_path.exists():
            return False, f"文件不存在: {file_path.name}"

        ext = file_path.suffix.lower()
        if ext not in SUPPORTED_FORMATS:
            return False, f"不支持的格式: {ext}\n支持的格式: WAV/M4A/MP3/FLAC/OGG"

        # 文件大小检查
        size_mb = file_path.stat().st_size / (1024 * 1024)
        if size_mb > MAX_FILE_SIZE_MB:
            return False, f"文件过大 ({size_mb:.1f} MB)\n请压缩至 {MAX_FILE_SIZE_MB} MB 以下"

        # Magic number 验证
        if ext in MAGIC_NUMBERS:
            with open(file_path, "rb") as f:
                header = f.read(4)
            if not header.startswith(MAGIC_NUMBERS[ext]):
                return False, f"文件已损坏或格式不正确: {file_path.name}"

        return True, ""

    @staticmethod
    def _ffmpeg_read(file_path: Path) -> Tuple[np.ndarray, int]:
        """使用 ffmpeg 读取音频，返回 (samples, sample_rate)"""
        import tempfile, os
        tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        tmp.close()
        try:
            subprocess.run(
                ["ffmpeg", "-y", "-i", str(file_path), "-ar", "16000", "-ac", "1",
                 "-acodec", "pcm_s16le", tmp.name],
                check=True, capture_output=True
            )
            audio, sr = sf.read(tmp.name)
            return audio, sr
        finally:
            os.unlink(tmp.name)

    @staticmethod
    def preprocess(file_path: Path, preview: bool = False) -> np.ndarray:
        """
        预处理音频为 16kHz 单声道

        Args:
            file_path: 音频文件路径
            preview: 是否预览模式（只处理前60秒）

        Returns:
            numpy array (samples,)

        Raises:
            AudioProcessingError: 处理失败
        """
        try:
            ext = file_path.suffix.lower()
            if ext in _FFMPEG_FORMATS:
                audio, sample_rate = AudioProcessor._ffmpeg_read(file_path)
            else:
                audio, sample_rate = sf.read(str(file_path))
                if len(audio.shape) > 1:
                    audio = audio.mean(axis=1)

            # 重采样为 16kHz
            if sample_rate != 16000:
                audio = AudioProcessor._resample(audio, sample_rate, 16000)

            # 时长检查
            duration = len(audio) / 16000
            if duration > MAX_DURATION_SECONDS:
                raise AudioProcessingError(
                    f"音频过长 ({duration / 60:.1f} 分钟)\n最大支持 {MAX_DURATION_SECONDS / 60} 分钟"
                )

            # 归一化
            audio = audio.astype(np.float32)
            if audio.max() != 0:
                audio = audio / (np.abs(audio).max() + 1e-8)

            # 预览模式：只取前60秒
            if preview:
                audio = audio[:60 * 16000]

            return audio

        except sf.SoundFileError as e:
            raise AudioProcessingError(f"音频读取失败: {e}")
        except subprocess.CalledProcessError as e:
            raise AudioProcessingError(f"音频转换失败: {e.stderr.decode() if e.stderr else e}")
        except Exception as e:
            raise AudioProcessingError(f"音频处理失败: {e}")

    @staticmethod
    def _resample(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
        """简单线性重采样"""
        if orig_sr == target_sr:
            return audio

        duration = len(audio) / orig_sr
        target_length = int(duration * target_sr)

        indices = np.linspace(0, len(audio) - 1, target_length)
        return np.interp(indices, np.arange(len(audio)), audio).astype(np.float32)

    @staticmethod
    def get_duration(file_path: Path) -> float:
        """获取音频时长（秒）"""
        try:
            ext = file_path.suffix.lower()
            if ext in _FFMPEG_FORMATS:
                result = subprocess.run(
                    ["ffprobe", "-v", "error", "-show_entries", "format=duration",
                     "-of", "default=noprint_wrappers=1:nokey=1", str(file_path)],
                    capture_output=True, text=True, check=True
                )
                return float(result.stdout.strip())
            info = sf.info(str(file_path))
            return info.duration
        except:
            return 0.0
