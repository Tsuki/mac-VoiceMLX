"""VoiceMLX 异常定义"""


class VoiceMLXError(Exception):
    """基础异常"""
    pass


class ModelDownloadError(VoiceMLXError):
    """模型下载失败"""
    pass


class ModelLoadError(VoiceMLXError):
    """模型加载失败"""
    pass


class AudioProcessingError(VoiceMLXError):
    """音频处理失败"""
    pass


class ModelNotFoundError(VoiceMLXError):
    """模型未找到"""
    pass
