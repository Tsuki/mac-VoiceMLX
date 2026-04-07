"""VoiceMLX UI 样式常量 - 布局和尺寸"""
from PySide6.QtCore import QSize
from PySide6.QtGui import QFont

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
