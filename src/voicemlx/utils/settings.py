"""VoiceMLX 用户设置管理"""
from pathlib import Path
from typing import Optional


APP_NAME = "VoiceMLX"
APP_ORG = "VoiceMLX"


def get_settings():
    """获取 QSettings 实例（lazy import 以避免非 Qt 環境失敗）"""
    from PySide6.QtCore import QSettings
    return QSettings(APP_ORG, APP_NAME)


def get_app_cache_dir() -> Path:
    """获取应用缓存目录"""
    # macOS: ~/Library/Application Support/VoiceMLX
    return Path.home() / "Library" / "Application Support" / APP_NAME


def get_selected_model() -> Optional[str]:
    """获取上次选择的模型"""
    return get_settings().value("selected_model", None)


def set_selected_model(model_key: str) -> None:
    """保存选择的模型"""
    get_settings().setValue("selected_model", model_key)


def get_selected_language() -> str:
    """获取选择的语言"""
    return get_settings().value("selected_language", "auto")


def set_selected_language(language: str) -> None:
    """保存选择的语言"""
    get_settings().setValue("selected_language", language)


def get_recent_files() -> list[str]:
    """获取最近文件列表（最多5个）"""
    files = get_settings().value("recent_files", [])
    if isinstance(files, str):
        files = [files] if files else []
    return files[:5]


def add_recent_file(file_path: str) -> None:
    """添加最近文件"""
    files = get_recent_files()
    # 移除已存在的
    files = [f for f in files if f != file_path]
    # 添加到开头
    files.insert(0, file_path)
    # 保留最多5个
    files = files[:5]
    get_settings().setValue("recent_files", files)
