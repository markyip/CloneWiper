"""Small animated widgets: toast messages, a smooth progress bar, elided labels."""
import ctypes
import sys

from PySide6.QtCore import QEasingCurve, QPropertyAnimation, QTimer, Qt, Signal
from PySide6.QtWidgets import (
    QFrame, QGraphicsOpacityEffect, QHBoxLayout, QLabel, QProgressBar, QPushButton, QSizePolicy,
)


def motion_ms(duration: int) -> int:
    """Animation length, or 0 when Windows is set to show no animations."""
    if sys.platform.startswith("win"):
        try:
            enabled = ctypes.c_int(1)
            ctypes.windll.user32.SystemParametersInfoW(0x1042, 0, ctypes.byref(enabled), 0)
            if not enabled.value:
                return 0
        except Exception:
            pass
    return duration


class ElidedLabel(QLabel):
    """Label that shortens the middle of a path instead of cutting off its end."""

    def __init__(self, text: str, parent=None):
        super().__init__(parent)
        self._full_text = text
        self.setMinimumWidth(40)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.setText(text)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.setText(self.fontMetrics().elidedText(
            self._full_text, Qt.TextElideMode.ElideMiddle, self.width()
        ))


class SmoothProgressBar(QProgressBar):
    """Progress bar that glides forward, and jumps back when a new step starts."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setRange(0, 1000)
        self._target = 0
        self._glide = QPropertyAnimation(self, b"value", self)
        self._glide.setEasingCurve(QEasingCurve.Type.OutCubic)

    def percent(self) -> int:
        return self._target // 10

    def set_fraction(self, fraction: float):
        target = int(max(0.0, min(1.0, fraction)) * 1000)
        if target == self._target:
            return
        duration = motion_ms(220) if target > self._target else 0
        self._target = target
        self._glide.stop()
        if not duration or not self.isVisible():
            self.setValue(target)
            return
        self._glide.setDuration(duration)
        self._glide.setStartValue(self.value())
        self._glide.setEndValue(target)
        self._glide.start()


class Toast(QFrame):
    """Short message above the footer, with an optional action such as Undo."""

    action_clicked = Signal()

    def __init__(self, parent, colors: dict):
        super().__init__(parent)
        self.setObjectName("toast")
        self.setStyleSheet(f"""
            QFrame#toast {{
                background-color: {colors['on_surface']};
                border: none;
                border-radius: 12px;
            }}
            QFrame#toast QLabel {{
                color: {colors['surface']};
                background: transparent;
                font-size: 13px;
                font-weight: 500;
            }}
            QFrame#toast QPushButton {{
                color: {colors['primary_container']};
                background: transparent;
                border: none;
                border-radius: 8px;
                padding: 6px 12px;
                font-size: 13px;
                font-weight: 700;
            }}
            QFrame#toast QPushButton:hover {{ background-color: rgba(79, 55, 139, 0.14); }}
            QFrame#toast QPushButton:pressed {{ background-color: rgba(79, 55, 139, 0.26); }}
        """)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(18, 8, 10, 8)
        layout.setSpacing(12)
        self.label = QLabel()
        self.button = QPushButton()
        self.button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.button.clicked.connect(self._on_action)
        layout.addWidget(self.label)
        layout.addWidget(self.button)

        self._effect = QGraphicsOpacityEffect(self)
        self.setGraphicsEffect(self._effect)
        self._fade = QPropertyAnimation(self._effect, b"opacity", self)
        self._fade.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._fade.finished.connect(self._on_faded)
        self._slide = QPropertyAnimation(self, b"pos", self)
        self._slide.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self.dismiss)
        self._leaving = False
        self.bottom_margin = 24
        self.hide()

    def show_message(self, text: str, action: str = ""):
        self.label.setText(text)
        self.button.setText(action)
        self.button.setVisible(bool(action))
        self.setMinimumHeight(48)
        self.adjustSize()
        self._leaving = False
        self.show()
        self.raise_()
        self.reposition()
        end = self.pos()
        duration = motion_ms(200)
        self._fade.stop()
        self._slide.stop()
        if duration:
            self._fade.setDuration(duration)
            self._fade.setStartValue(0.0)
            self._fade.setEndValue(1.0)
            self._slide.setDuration(duration)
            self._slide.setStartValue(end + type(end)(0, 16))
            self._slide.setEndValue(end)
            self._fade.start()
            self._slide.start()
        else:
            self._effect.setOpacity(1.0)
        self._timer.start(8000 if action else 4000)

    def reposition(self):
        parent = self.parentWidget()
        if parent is not None:
            self._slide.stop()
            self.move(
                (parent.width() - self.width()) // 2,
                parent.height() - self.height() - self.bottom_margin,
            )

    def dismiss(self):
        self._timer.stop()
        if not self.isVisible():
            return
        self._leaving = True
        duration = motion_ms(160)
        self._fade.stop()
        if not duration:
            self._on_faded()
            return
        self._fade.setDuration(duration)
        self._fade.setStartValue(self._effect.opacity())
        self._fade.setEndValue(0.0)
        self._fade.start()

    def enterEvent(self, event):
        self._timer.stop()  # Do not vanish while the pointer is on the button.
        super().enterEvent(event)

    def leaveEvent(self, event):
        if not self._leaving:
            self._timer.start(3000)
        super().leaveEvent(event)

    def _on_faded(self):
        if self._leaving:
            self.hide()

    def _on_action(self):
        self.dismiss()
        self.action_clicked.emit()
