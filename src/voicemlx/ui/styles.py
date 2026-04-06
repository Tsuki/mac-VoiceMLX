"""VoiceMLX UI 样式常量 - 现代 macOS Sonoma 风格"""
from PySide6.QtCore import QSize
from PySide6.QtGui import QColor, QFont, QIcon

# Color Scheme - macOS Sonoma Inspired
COLOR_PRIMARY = QColor("#007AFF")
COLOR_PRIMARY_LIGHT = QColor("#0A84FF")
COLOR_SUCCESS = QColor("#30D158")
COLOR_WARNING = QColor("#FF9F0A")
COLOR_ERROR = QColor("#FF453A")

# Background layers
COLOR_WINDOW_BG = QColor("#1C1C1E")        # Dark window background
COLOR_SIDEBAR_BG = QColor("#2C2C2E")       # Sidebar dark
COLOR_SURFACE = QColor("#2C2C2E")          # Card/panel surface
COLOR_SURFACE_LIFTED = QColor("#3A3A3C")   # Elevated surface
COLOR_BORDER = QColor("#48484A")           # Subtle border
COLOR_BORDER_LIGHT = QColor("#636366")      # Visible border

# Text colors
COLOR_TEXT_PRIMARY = QColor("#FFFFFF")
COLOR_TEXT_SECONDARY = QColor("#8E8E93")
COLOR_TEXT_TERTIARY = QColor("#636366")

# Interactive states
COLOR_PRIMARY_HOVER = QColor("#0A84FF")
COLOR_PRIMARY_PRESSED = QColor("#0056B3")
COLOR_SURFACE_HOVER = QColor("#3A3A3C")

# Typography
FONT_FAMILY = "SF Pro Display, -apple-system, BlinkMacSystemFont, Segoe UI"
FONT_SIZE_TITLE = 17
FONT_SIZE_HEADING = 15
FONT_SIZE_BODY = 14
FONT_SIZE_CAPTION = 12
FONT_SIZE_SMALL = 11

# Sizing
SIDEBAR_WIDTH = 240
CONTENT_MIN_WIDTH = 500
DROP_ZONE_MIN_HEIGHT = 220
BUTTON_HEIGHT = 36
BUTTON_HEIGHT_SM = 30
SPACING_XS = 4
SPACING_SMALL = 8
SPACING_MEDIUM = 12
SPACING_LARGE = 16
SPACING_XL = 24
SPACING_XXL = 32

# Border radius
RADIUS_SMALL = 6
RADIUS_MEDIUM = 10
RADIUS_LARGE = 14
RADIUS_XL = 18

# Shadows
SHADOW_SUBTLE = "0 1px 2px rgba(0,0,0,0.3)"
SHADOW_CARD = "0 4px 12px rgba(0,0,0,0.25)"
SHADOW_POPUP = "0 8px 32px rgba(0,0,0,0.4)"


def font_title() -> QFont:
    f = QFont(FONT_FAMILY)
    f.setPixelSize(FONT_SIZE_TITLE)
    f.setWeight(QFont.Weight.DemiBold)
    return f


def font_heading() -> QFont:
    f = QFont(FONT_FAMILY)
    f.setPixelSize(FONT_SIZE_HEADING)
    f.setWeight(QFont.Weight.DemiBold)
    return f


def font_body() -> QFont:
    f = QFont(FONT_FAMILY)
    f.setPixelSize(FONT_SIZE_BODY)
    f.setWeight(QFont.Weight.Normal)
    return f


def font_caption() -> QFont:
    f = QFont(FONT_FAMILY)
    f.setPixelSize(FONT_SIZE_CAPTION)
    f.setWeight(QFont.Weight.Normal)
    return f


def font_small() -> QFont:
    f = QFont(FONT_FAMILY)
    f.setPixelSize(FONT_SIZE_SMALL)
    f.setWeight(QFont.Weight.Normal)
    return f


def icon_microphone() -> QIcon:
    """SF Symbol microphone.fill"""
    return QIcon.fromTheme("audio-input-microphone", QIcon(":/icons/mic.svg"))


def icon_folder() -> QIcon:
    """SF Symbol folder.fill"""
    return QIcon.fromTheme("folder", QIcon(":/icons/folder.svg"))
