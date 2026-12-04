"""Interactive Qt display canvas handling scaling, pointer tracking, ROI drag, and HUD click hits."""

import math
import cv2
import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from .theme import HAS_BGR888


class DarkCanvasWidget(QtWidgets.QWidget):
    mouse_moved = QtCore.Signal(int, int)
    mouse_left = QtCore.Signal()
    anchor_set = QtCore.Signal(int, int)
    anchor_cleared = QtCore.Signal()
    roi_drag_started = QtCore.Signal(int, int)
    roi_drag_updated = QtCore.Signal(int, int)
    roi_drag_finished = QtCore.Signal(int, int)
    roi_cleared = QtCore.Signal()
    wheel_zoom = QtCore.Signal(int)
    copy_path_clicked = QtCore.Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMouseTracking(True)
        SP = QtWidgets.QSizePolicy.Policy
        self.setSizePolicy(SP.Expanding, SP.Expanding)
        self._pixmap = None
        self._img_buf = None
        self._source_w = 0
        self._source_h = 0
        self._draw_rect = QtCore.QRect()
        self._heatmap_source_rect = QtCore.QRect()
        self._copy_hitboxes = {}
        self._dragging_roi = False
        self._fullscreen = False

    def set_heatmap_source_rect(self, rect: QtCore.QRect):
        self._heatmap_source_rect = QtCore.QRect(rect)

    def set_copy_hitboxes(self, hitboxes: dict):
        self._copy_hitboxes = dict(hitboxes) if hitboxes else {}

    def set_bgr_frame(self, bgr_img: np.ndarray, fullscreen: bool = False):
        h, w = bgr_img.shape[:2]
        self._source_w = w
        self._source_h = h
        self._fullscreen = bool(fullscreen)

        if HAS_BGR888:
            contig = np.ascontiguousarray(bgr_img)
            self._img_buf = contig
            qimg = QtGui.QImage(contig.data, w, h, w * 3, QtGui.QImage.Format.Format_BGR888)
        else:
            rgb = np.ascontiguousarray(cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB))
            self._img_buf = rgb
            qimg = QtGui.QImage(rgb.data, w, h, w * 3, QtGui.QImage.Format.Format_RGB888)

        self._pixmap = QtGui.QPixmap.fromImage(qimg)
        self.update()

    def _compute_draw_rect(self) -> QtCore.QRect:
        if self._source_w <= 0 or self._source_h <= 0:
            return QtCore.QRect()
        avail_w = self.width()
        avail_h = self.height()

        if not self._fullscreen and avail_w >= self._source_w and avail_h >= self._source_h:
            draw_x = (avail_w - self._source_w) // 2
            draw_y = (avail_h - self._source_h) // 2
            return QtCore.QRect(draw_x, draw_y, self._source_w, self._source_h)

        scale_f = min(avail_w / float(self._source_w), avail_h / float(self._source_h))
        draw_w = max(1, int(round(self._source_w * scale_f)))
        draw_h = max(1, int(round(self._source_h * scale_f)))
        draw_x = (avail_w - draw_w) // 2
        draw_y = (avail_h - draw_h) // 2
        return QtCore.QRect(draw_x, draw_y, draw_w, draw_h)

    @staticmethod
    def _event_pos_xy(event: QtGui.QMouseEvent):
        pos = event.position()
        return int(pos.x()), int(pos.y())

    def _map_to_source(self, wx: int, wy: int, clamp: bool = False):
        rect = self._compute_draw_rect()
        self._draw_rect = rect
        if rect.isEmpty() or self._source_w <= 0 or self._source_h <= 0:
            return None

        if not clamp and not rect.contains(wx, wy):
            return -1, -1

        rel_x = (wx - rect.x()) / float(rect.width())
        rel_y = (wy - rect.y()) / float(rect.height())
        sx = int(math.floor(rel_x * self._source_w))
        sy = int(math.floor(rel_y * self._source_h))
        if clamp:
            sx = max(0, min(self._source_w - 1, sx))
            sy = max(0, min(self._source_h - 1, sy))
        return sx, sy

    def _find_copy_hit(self, sx: int, sy: int):
        if sx < 0 or sy < 0:
            return None, None
        for key, (rect, full_path) in self._copy_hitboxes.items():
            if rect.contains(sx, sy):
                return key, full_path
        return None, None

    def _update_hover_cursor(self, sx: int, sy: int):
        CS = QtCore.Qt.CursorShape
        key, full_path = self._find_copy_hit(sx, sy)
        if key is not None:
            self.setCursor(CS.PointingHandCursor)
            self.setToolTip(f"Click to copy path:\n{full_path}")
            return
        self.setToolTip("")
        if sx >= 0 and sy >= 0 and self._heatmap_source_rect.contains(sx, sy):
            self.setCursor(CS.CrossCursor)
        else:
            self.setCursor(CS.ArrowCursor)

    def paintEvent(self, event: QtGui.QPaintEvent):
        painter = QtGui.QPainter(self)
        painter.fillRect(self.rect(), QtGui.QColor(14, 14, 16))
        if self._pixmap is None:
            return

        self._draw_rect = self._compute_draw_rect()
        if not self._draw_rect.isEmpty():
            if self._draw_rect.width() != self._source_w or self._draw_rect.height() != self._source_h:
                painter.setRenderHint(QtGui.QPainter.RenderHint.SmoothPixmapTransform, True)
            painter.drawPixmap(self._draw_rect, self._pixmap)

    def mouseMoveEvent(self, event: QtGui.QMouseEvent):
        wx, wy = self._event_pos_xy(event)
        mapped = self._map_to_source(wx, wy, clamp=self._dragging_roi)
        if mapped is not None:
            self._update_hover_cursor(mapped[0], mapped[1])
            self.mouse_moved.emit(mapped[0], mapped[1])
            if self._dragging_roi:
                self.roi_drag_updated.emit(mapped[0], mapped[1])
        super().mouseMoveEvent(event)

    def leaveEvent(self, event: QtCore.QEvent):
        if not self._dragging_roi:
            self.setToolTip("")
            self.setCursor(QtCore.Qt.CursorShape.ArrowCursor)
            self.mouse_left.emit()
        super().leaveEvent(event)

    def mousePressEvent(self, event: QtGui.QMouseEvent):
        MB = QtCore.Qt.MouseButton
        KM = QtCore.Qt.KeyboardModifier
        wx, wy = self._event_pos_xy(event)
        if event.button() == MB.LeftButton:
            if event.modifiers() & KM.ShiftModifier:
                mapped = self._map_to_source(wx, wy, clamp=False)
                if mapped is not None and mapped[0] >= 0 and self._heatmap_source_rect.contains(mapped[0], mapped[1]):
                    self._dragging_roi = True
                    self.roi_drag_started.emit(mapped[0], mapped[1])
            else:
                mapped = self._map_to_source(wx, wy, clamp=False)
                if mapped is not None and mapped[0] >= 0:
                    key, _ = self._find_copy_hit(mapped[0], mapped[1])
                    if key is not None:
                        self.copy_path_clicked.emit(key)
                        event.accept()
                        return
                    self.anchor_set.emit(mapped[0], mapped[1])
        elif event.button() == MB.RightButton:
            self._dragging_roi = False
            if event.modifiers() & KM.ShiftModifier:
                self.roi_cleared.emit()
            else:
                self.anchor_cleared.emit()
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event: QtGui.QMouseEvent):
        if event.button() == QtCore.Qt.MouseButton.LeftButton and self._dragging_roi:
            self._dragging_roi = False
            wx, wy = self._event_pos_xy(event)
            mapped = self._map_to_source(wx, wy, clamp=True)
            if mapped is not None:
                self.roi_drag_finished.emit(mapped[0], mapped[1])
        super().mouseReleaseEvent(event)

    def wheelEvent(self, event: QtGui.QWheelEvent):
        delta = int(event.angleDelta().y())
        if delta != 0:
            self.wheel_zoom.emit(1 if delta > 0 else -1)
            event.accept()
            return
        super().wheelEvent(event)