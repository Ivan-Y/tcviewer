"""Qt theme palette and platform image/widget capability flags."""

from PySide6 import QtGui, QtWidgets

HAS_BGR888 = hasattr(QtGui.QImage, "Format_BGR888")
WIDGET_MAX_SIZE = getattr(QtWidgets, "QWIDGETSIZE_MAX", 16777215)


def build_dark_palette() -> QtGui.QPalette:
    palette = QtGui.QPalette()
    bg = QtGui.QColor(18, 18, 22)
    panel = QtGui.QColor(26, 26, 32)
    text = QtGui.QColor(232, 234, 240)
    disabled = QtGui.QColor(120, 124, 134)
    highlight = QtGui.QColor(52, 108, 168)

    CR = QtGui.QPalette.ColorRole
    CG = QtGui.QPalette.ColorGroup

    palette.setColor(CR.Window, bg)
    palette.setColor(CR.WindowText, text)
    palette.setColor(CR.Base, panel)
    palette.setColor(CR.AlternateBase, bg)
    palette.setColor(CR.ToolTipBase, panel)
    palette.setColor(CR.ToolTipText, text)
    palette.setColor(CR.Text, text)
    palette.setColor(CR.Button, panel)
    palette.setColor(CR.ButtonText, text)
    palette.setColor(CR.BrightText, QtGui.QColor(255, 90, 90))
    palette.setColor(CR.Link, QtGui.QColor(110, 180, 255))
    palette.setColor(CR.Highlight, highlight)
    palette.setColor(CR.HighlightedText, QtGui.QColor(255, 255, 255))

    palette.setColor(CG.Disabled, CR.WindowText, disabled)
    palette.setColor(CG.Disabled, CR.Text, disabled)
    palette.setColor(CG.Disabled, CR.ButtonText, disabled)
    return palette