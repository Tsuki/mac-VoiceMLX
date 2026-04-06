"""VoiceMLX UI 样式常量 - Qt Fusion macOS 风格"""
from PySide6.QtCore import QSize
from PySide6.QtGui import QColor, QFont

# Color Scheme
COLOR_PRIMARY = QColor("#007AFF")
COLOR_SUCCESS = QColor("#34C759")
COLOR_WARNING = QColor("#FF9500")
COLOR_ERROR = QColor("#FF3B30")
COLOR_BACKGROUND = QColor("#F5F5F7")
COLOR_SURFACE = QColor("#FFFFFF")
COLOR_BORDER = QColor("#E5E5EA")
COLOR_TEXT_PRIMARY = QColor("#1D1D1F")
COLOR_TEXT_SECONDARY = QColor("#86868B")

# Typography
FONT_FAMILY = "SF Pro Display, -apple-system, BlinkMacSystemFont"
FONT_SIZE_TITLE = 16
FONT_SIZE_BODY = 13
FONT_SIZE_CAPTION = 11

# Sizing
SIDEBAR_WIDTH = 250
DROP_ZONE_MIN_HEIGHT = 200
BUTTON_HEIGHT = 32
SPACING_SMALL = 8
SPACING_MEDIUM = 16
SPACING_LARGE = 24


def font_title() -> QFont:
    f = QFont(FONT_FAMILY)
    f.setPixelSize(FONT_SIZE_TITLE)
    f.setWeight(QFont.Weight.Medium)
    return f


def font_body() -> QFont:
    f = QFont(FONT_FAMILY)
    f.setPixelSize(FONT_SIZE_BODY)
    return f


def font_caption() -> QFont:
    f = QFont(FONT_FAMILY)
    f.setPixelSize(FONT_SIZE_CAPTION)
    return f
