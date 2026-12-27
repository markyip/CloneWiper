"""
CloneWiper - Qt UI Implementation

Modern UI implementation using PySide6 with Material Design 3 styling.
Qt UI provides excellent performance when handling large result sets and supports rich interactive features.

Key Features:
    - Material Design 3 styled interface
    - Horizontal comparison strip for each duplicate group
    - Asynchronous thumbnail loading (using QThreadPool)
    - Thread-safe signal/slot mechanism
    - Pagination for large result sets
    - Browse path memory functionality

Dependencies:
    - PySide6 >= 6.5.0
    - Pillow (image processing)
    - ImageHash (perceptual hashing, optional)
    - OpenCV (video thumbnails, optional)
    - PyMuPDF (PDF thumbnails, optional)

Author: Mark Yip
Version: 2.0
"""
import sys
import os
import logging
import re
import ctypes
import ctypes.wintypes
from typing import Callable, Dict, List, Optional, Set, Tuple
from collections import OrderedDict
import time
import threading

logger = logging.getLogger(__name__)

try:
    from PySide6.QtWidgets import (  # type: ignore[reportMissingImports]
        QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
        QPushButton, QLabel, QLineEdit, QCheckBox, QComboBox, QScrollArea,
        QFrame, QListView, QStyledItemDelegate, QStyleOptionViewItem,
        QSizePolicy, QMessageBox, QFileDialog, QProgressBar, QGridLayout, QScrollBar, QLayout,
        QListWidget, QListWidgetItem, QDialogButtonBox, QDialog, QStyleOptionComboBox, QStyle,
        QMenu
    )
    from PySide6.QtCore import (  # type: ignore[reportMissingImports]
        Qt, QSize, QThread, QThreadPool, QRunnable, Signal, QObject, QModelIndex,
        QAbstractListModel, QRect, QPoint, QTimer, QMutex, QWaitCondition, Slot, QSettings,
        QVariantAnimation, QEasingCurve, QPropertyAnimation, QEvent, QBuffer, QUrl
    )
    from PySide6.QtGui import (  # type: ignore[reportMissingImports]
        QPixmap, QPainter, QFont, QColor, QPen, QBrush, QImage, QIcon, QPainterPath,
        QDragEnterEvent, QDropEvent, QRegion, QAction, QDesktopServices, QCursor, QKeySequence, QShortcut
    )
    PYSIDE6_AVAILABLE = True
except ImportError:
    PYSIDE6_AVAILABLE = False
    print("Warning: PySide6 not found. Please install it with 'pip install PySide6'")

from core.ui_feedback import ElidedLabel, SmoothProgressBar, Toast, motion_ms
from core.engine import ScanEngine, FileItem, Group
from core.reviewed_groups import (
    ReviewIndex,
    filter_reviewed_groups,
    forget_group,
    group_key,
    load_reviewed_groups,
    remember_group,
    save_reviewed_groups,
)


def _resolve_favicon_path() -> Optional[str]:
    """Locate favicon.ico for dev runs and PyInstaller onefile bundles."""
    candidates: List[str] = []
    if getattr(sys, 'frozen', False):
        meipass = getattr(sys, '_MEIPASS', '')
        if meipass:
            candidates.extend([
                os.path.join(meipass, 'icons', 'favicon.ico'),
                os.path.join(meipass, 'favicon.ico'),
            ])
    script_dir = os.path.dirname(os.path.abspath(__file__))
    candidates.extend([
        os.path.join(script_dir, 'icons', 'favicon.ico'),
        os.path.join(script_dir, 'favicon.ico'),
        os.path.join(os.getcwd(), 'icons', 'favicon.ico'),
        os.path.join(os.getcwd(), 'favicon.ico'),
    ])
    seen: set = set()
    for path in candidates:
        norm = os.path.normpath(path)
        if norm in seen:
            continue
        seen.add(norm)
        if os.path.isfile(norm):
            return norm
    return None


def _load_app_icon() -> Optional['QIcon']:
    """Load application icon from resolved favicon path."""
    if not PYSIDE6_AVAILABLE:
        return None
    icon_path = _resolve_favicon_path()
    if not icon_path:
        return None
    try:
        icon = QIcon(icon_path)
        return icon if not icon.isNull() else None
    except Exception:
        return None
from core.thumbnail_cache import PersistentThumbnailCache

if not PYSIDE6_AVAILABLE:
    print("Qt UI requires PySide6. Please install it with: pip install PySide6")
    sys.exit(1)



def format_byte_size(size_bytes: float) -> str:
    """Compact size label for summaries and group headers."""
    value = float(size_bytes or 0)
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1024.0:
            return f"{value:.1f} {unit}"
        value /= 1024.0
    return f"{value:.1f} TB"


# Material Design 3 Dark Color Palette
MD3_COLORS = {
    'primary': "#D0BCFF",        # Light Purple/Lavender
    'on_primary': "#381E72",
    'primary_container': "#4F378B",
    'on_primary_container': "#EADDFF",
    'secondary': "#CCC2DC",
    'on_secondary': "#332D41",
    'surface': "#1C1B1F",        # Dark Surface
    'on_surface': "#E6E1E5",
    'surface_variant': "#49454F", # Darker Gray
    'on_surface_variant': "#CAC4D0",
    'outline': "#938F99",
    'error': "#F2B8B5",
    'on_error': "#601410",
    'error_container': "#8C1D18",
    'success': "#A5D6A7",        # Light Green
    'on_success': "#1B5E20",
    'bg_subtle': "#2B2930",      # Deep Gray
    'bg_tertiary': "#141218"     # Pure Dark
}


def blend_colors(start: str, end: str, amount: float) -> QColor:
    """Colour between two others, for hover and selection transitions."""
    a, b = QColor(start), QColor(end)
    amount = max(0.0, min(1.0, amount))
    return QColor(*(
        round(x + (y - x) * amount)
        for x, y in ((a.red(), b.red()), (a.green(), b.green()), (a.blue(), b.blue()))
    ))


class ToggleSwitch(QWidget):
    """Material Design 3 style Toggle Switch."""
    toggled = Signal(bool)

    def __init__(self, parent=None, active_color="#D0BCFF", bg_color="#49454F"):
        super().__init__(parent)
        self.setFixedSize(52, 32)
        self._checked = False
        self._active_color = active_color
        self._bg_color = bg_color
        self._circle_pos = 4
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._animation = QVariantAnimation(self)
        self._animation.setDuration(200)
        self._animation.setEasingCurve(QEasingCurve.Type.InOutQuad)
        self._animation.valueChanged.connect(self._update_pos)
        self.setStyleSheet("background-color: transparent;") # Ensure transparent background
        self.toggled.emit(self._checked)

    def _update_pos(self, value):
        self._circle_pos = value
        self.update()

    def isChecked(self):
        return self._checked

    def setChecked(self, value):
        if self._checked != value:
            self._checked = value
            start = self._circle_pos
            end = 24 if self._checked else 4
            self._animation.setStartValue(start)
            self._animation.setEndValue(end)
            self._animation.start()
            self.toggled.emit(self._checked)

    def mousePressEvent(self, event):
        self.setChecked(not self._checked)

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key.Key_Space, Qt.Key.Key_Return):
            self.setChecked(not self._checked)
        else:
            super().keyPressEvent(event)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        
        # Widget dimensions
        widget_height = self.height()  # 32px
        track_height = 24
        track_y = (widget_height - track_height) // 2  # Center the track vertically (4px from top)
        
        # Track
        color = blend_colors(self._bg_color, self._active_color, (self._circle_pos - 4) / 20)
        painter.setBrush(color)
        painter.setPen(QPen(QColor(MD3_COLORS['on_surface']), 2) if self.hasFocus() else Qt.PenStyle.NoPen)
        painter.drawRoundedRect(0, track_y, 52, track_height, 12, 12)
        
        # Thumb - center vertically within track
        thumb_color = QColor("#381E72") if self._checked else QColor("#CAC4D0")
        painter.setBrush(thumb_color)
        size = 16 if not self._checked else 20
        thumb_center_y = track_y + track_height // 2  # Center of track
        y_off = thumb_center_y - size // 2  # Center thumb vertically
        painter.drawEllipse(self._circle_pos, y_off, size, size)

class CustomTitleBar(QFrame):
    """Material Design 3 style custom title bar for frameless window."""
    def __init__(self, parent=None, title="CloneWiper"):
        super().__init__(parent)
        self.parent = parent
        self.setFixedHeight(48)
        self.setStyleSheet(f"""
            QFrame {{
                background-color: {MD3_COLORS['bg_tertiary']};
                border-bottom: 1px solid {MD3_COLORS['surface_variant']};
            }}
        """)
        
        layout = QHBoxLayout(self)
        layout.setContentsMargins(16, 0, 8, 0)
        layout.setSpacing(8)
        
        # Logo Icon (Favicon)
        self.icon_label = QLabel()
        self.icon_label.setFixedSize(28, 28)
        self.icon_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.icon_label.setStyleSheet("background-color: transparent; border: none;")
        
        # Load favicon for title bar logo
        icon_loaded = False
        app_icon = _load_app_icon()
        if app_icon is not None:
            try:
                pixmap = app_icon.pixmap(28, 28)
                if not pixmap.isNull():
                    self.icon_label.setPixmap(pixmap)
                    icon_loaded = True
            except Exception:
                pass
        
        if not icon_loaded:
            # Fallback to 'C' if favicon not found
            self.icon_label.setText("C")
            self.icon_label.setStyleSheet(f"""
                background-color: {MD3_COLORS['primary']};
                color: {MD3_COLORS['on_primary']};
                border-radius: 14px;
                font-weight: bold;
                font-size: 16px;
            """)
        layout.addWidget(self.icon_label)
        
        self.title_label = QLabel(title)
        self.title_label.setStyleSheet(f"""
            color: {MD3_COLORS['on_surface']};
            font-size: 14px;
            font-weight: 500;
            font-family: 'Roboto', 'Segoe UI', sans-serif;
        """)
        layout.addWidget(self.title_label)
        
        layout.addStretch()
        
        # Window Controls
        control_btn_style = f"""
            QPushButton {{
                background-color: transparent;
                color: {MD3_COLORS['on_surface_variant']};
                border: none;
                width: 44px;
                height: 32px;
                font-size: 16px;
            }}
            QPushButton:hover {{ background-color: rgba(255, 255, 255, 0.1); }}
        """
        
        self.min_btn = QPushButton("—")
        self.min_btn.setStyleSheet(control_btn_style)
        self.min_btn.clicked.connect(self.parent.showMinimized)
        layout.addWidget(self.min_btn)
        
        self.max_btn = QPushButton("⬜")
        self.max_btn.setStyleSheet(control_btn_style)
        self.max_btn.clicked.connect(self._toggle_maximize)
        layout.addWidget(self.max_btn)
        
        self.close_btn = QPushButton("✕")
        self.close_btn.setStyleSheet(control_btn_style + "QPushButton:hover { background-color: #f44336; color: white; }")
        self.close_btn.clicked.connect(self.parent.close)
        layout.addWidget(self.close_btn)
        
        self._is_maximized = False
        self._dragging = False
        self._drag_pos = None

    def _toggle_maximize(self):
        # changeEvent updates the button, so ask the window rather than track it here.
        if self.parent.isMaximized():
            self.parent.showNormal()
        else:
            self.parent.showMaximized()

    def set_maximized_state(self, is_maximized: bool):
        """Keep the custom title bar state in sync with OS-driven window changes."""
        self._is_maximized = is_maximized
        self.max_btn.setText("❐" if is_maximized else "⬜")

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self._dragging = True
            self._drag_pos = event.globalPos() - self.parent.frameGeometry().topLeft()
            event.accept()

    def mouseMoveEvent(self, event):
        if self._dragging and not self._is_maximized:
            self.parent.move(event.globalPos() - self._drag_pos)
            event.accept()

    def mouseReleaseEvent(self, event):
        self._dragging = False

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self._toggle_maximize()
            event.accept()


class ThumbnailWorker(QRunnable):
    """Background worker for loading thumbnails."""
    STILL_IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.gif', '.bmp', '.tiff', '.tif', '.webp'}
    RAW_THUMB_EXTS = {
        '.cr2', '.crw', '.nef', '.nrw', '.arw', '.sr2', '.srf', '.srw', '.orf', '.raf',
        '.rw2', '.dng', '.raw', '.pef', '.ptx', '.rwl', '.3fr', '.ari', '.bay', '.cap',
        '.eip', '.iiq', '.cine', '.dcs', '.dcr', '.drf', '.erf', '.fff', '.mef', '.mos',
        '.mrw', '.r3d', '.rwz', '.x3f'
    }
    PERSISTENT_CACHE_EXTS = {
        '.pdf', '.epub', '.mobi', '.azw3',
        '.mp4', '.mkv', '.avi', '.mov', '.wmv', '.flv', '.webm', '.m4v',
        '.mp3', '.flac', '.m4a', '.aac', '.ogg', '.wma', '.opus', '.alac', '.ape', '.aiff',
    }
    
    class Signals(QObject):
        thumb_ready = Signal(str, QPixmap, float)  # path, pixmap, aspect_ratio
        meta_ready = Signal(str, str)  # path, metadata_text
        error = Signal(str, str)  # path, error_msg
        
        def __init__(self, parent=None):
            super().__init__(parent)
    
    def __init__(self, file_path: str, max_width: int, page_token: float, cache: Optional[PersistentThumbnailCache] = None):
        super().__init__()
        self.file_path = file_path
        self.max_width = max_width
        self.page_token = page_token
        self.cache = cache
        # Create signals object - must be created in main thread for proper signal/slot connection
        # The signals object will be moved to main thread in _request_thumbnail
        self.signals = ThumbnailWorker.Signals()

    def _should_use_persistent_cache(self) -> bool:
        ext = os.path.splitext(self.file_path)[1].lower()
        return ext in self.PERSISTENT_CACHE_EXTS

    def _save_thumbnail_cache(self, qimg: QImage, width: int, height: int):
        """Persist the generated thumbnail so heavy media formats are fast next session."""
        if not self.cache or qimg.isNull() or not self._should_use_persistent_cache():
            return
        try:
            buf = QBuffer()
            buf.open(QBuffer.OpenModeFlag.ReadWrite)
            qimg.save(buf, "JPG", 85)
            data = buf.data().data()
            st = os.stat(self.file_path)
            mtime = int(getattr(st, "st_mtime_ns", int(st.st_mtime * 1e9)))
            size = st.st_size
            self.cache.put(self.file_path, mtime, size, width, height, data)
        except Exception as e:
            logger.debug("Failed to cache %s: %s", self.file_path, e)
    
    def run(self):
        """Load thumbnail in background thread."""
        try:
            # logger.debug(f"DEBUG: ThumbnailWorker.run() called for {os.path.basename(self.file_path)}")
            ext = os.path.splitext(self.file_path)[1].lower()
            
            # --- PERSISTENT CACHE CHECK ---
            if self.cache and self._should_use_persistent_cache():
                try:
                    st = os.stat(self.file_path)
                    mtime = int(getattr(st, "st_mtime_ns", int(st.st_mtime * 1e9)))
                    size = st.st_size
                    
                    entry = self.cache.get_entry(self.file_path, mtime, size)
                    if entry:
                        cached_data, cached_w, cached_h = entry
                        qimg = QImage.fromData(cached_data)
                        if not qimg.isNull():
                            pixmap = QPixmap.fromImage(qimg)
                            aspect = 1.0
                            if qimg.height() > 0:
                                aspect = qimg.width() / qimg.height()
                            
                            self.signals.thumb_ready.emit(self.file_path, pixmap, aspect)
                            if ext in self.STILL_IMAGE_EXTS or ext in self.RAW_THUMB_EXTS:
                                if cached_w > 0 and cached_h > 0:
                                    label = f"{cached_w}x{cached_h}"
                                    if ext in self.RAW_THUMB_EXTS:
                                        label += " (RAW)"
                                    self.signals.meta_ready.emit(self.file_path, label)
                            return
                except Exception as e:
                    logger.debug("Cache read error: %s", e)
            # -------------------------------

            if ext in self.STILL_IMAGE_EXTS:
                try:
                    from PIL import Image, ImageOps
                    with Image.open(self.file_path) as img:
                        img = ImageOps.exif_transpose(img)
                        # Use draft mode for JPEG
                        if img.format == 'JPEG' and hasattr(img, 'draft'):
                            img.draft('RGB', (self.max_width, self.max_width * 3))
                        if img.mode in ('RGBA', 'P'):
                            img = img.convert('RGB')
                        
                        width, height = img.size
                        if width <= 0 or height <= 0:
                            return
                        
                        aspect = width / height
                        base_width = min(self.max_width, 512)
                        scale = base_width / width
                        new_height = int(height * scale)
                        new_height = min(new_height, base_width * 3)
                        
                        img_resized = img.resize((base_width, new_height), Image.Resampling.LANCZOS)
                        
                        # Convert to QPixmap
                        img_bytes = img_resized.tobytes('raw', 'RGB')
                        qimg = QImage(img_bytes, base_width, new_height, QImage.Format.Format_RGB888).copy()
                        pixmap = QPixmap.fromImage(qimg)
                        
                        self.signals.thumb_ready.emit(self.file_path, pixmap, aspect)
                        # Original pixel size, so a later cache hit can show it without reopening the file.
                        self._save_thumbnail_cache(qimg, width, height)
                        
                        meta = f"{width}x{height}"
                        self.signals.meta_ready.emit(self.file_path, meta)
                except Exception as e:
                    logger.debug(f"DEBUG: ThumbnailWorker error for {os.path.basename(self.file_path)}: {e}")
                    self.signals.error.emit(self.file_path, str(e))
            
            # RAW Image thumbnail (rawpy)
            elif ext in self.RAW_THUMB_EXTS:
                try:
                    import rawpy
                    from PIL import Image
                    import io
                    
                    with rawpy.imread(self.file_path) as raw:
                        try:
                            # Try to extract embedded thumbnail first (fast)
                            thumb = raw.extract_thumb()
                            if thumb.format == rawpy.ThumbFormat.JPEG:
                                img = Image.open(io.BytesIO(thumb.data))
                            else:
                                # Bitmap thumbnail
                                img = Image.fromarray(thumb.data)
                        except Exception:
                            # Fallback to full postprocess (slow)
                            rgb = raw.postprocess(use_camera_wb=True, no_auto_bright=True, bright=1.0)
                            img = Image.fromarray(rgb)
                        
                        if img.mode != 'RGB':
                            img = img.convert('RGB')
                            
                        width, height = img.size
                        aspect = width / height
                        base_width = min(self.max_width, 512)
                        scale = base_width / width
                        new_height = int(height * scale)
                        
                        img_resized = img.resize((base_width, new_height), Image.Resampling.LANCZOS)
                        
                        # Convert to QPixmap
                        img_bytes = img_resized.tobytes('raw', 'RGB')
                        qimg = QImage(img_bytes, base_width, new_height, QImage.Format.Format_RGB888).copy()
                        pixmap = QPixmap.fromImage(qimg)
                        
                        self.signals.thumb_ready.emit(self.file_path, pixmap, aspect)
                        
                        # Metadata (Use full RAW size if possible)
                        raw_h, raw_w = raw.sizes.height, raw.sizes.width
                        self._save_thumbnail_cache(qimg, raw_w, raw_h)
                        meta = f"{raw_w}x{raw_h} (RAW)"
                        self.signals.meta_ready.emit(self.file_path, meta)

                except Exception as e:
                    logger.debug(f"DEBUG: ThumbnailWorker RAW error for {os.path.basename(self.file_path)}: {e}")
                    self.signals.error.emit(self.file_path, str(e))
            
            # Video thumbnail (OpenCV)
            elif ext in {'.mp4', '.mkv', '.avi', '.mov', '.wmv', '.flv', '.webm', '.m4v'}:
                try:
                    try:
                        import cv2
                    except ImportError:
                        self.signals.error.emit(self.file_path, "OpenCV not available")
                        return
                    cap = cv2.VideoCapture(self.file_path)
                    if not cap.isOpened():
                        self.signals.error.emit(self.file_path, "Unable to open video")
                        return

                    video_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                    video_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                    fps = cap.get(cv2.CAP_PROP_FPS)
                    frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
                    duration_sec = int(frames / fps) if fps and fps > 0 else 0

                    ret, frame = cap.read()
                    cap.release()
                    
                    if ret:
                        from PIL import Image
                        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        img = Image.fromarray(frame_rgb)
                        width, height = img.size
                        aspect = width / height
                        base_width = min(self.max_width, 512)
                        scale = base_width / width
                        new_height = int(height * scale)
                        img_resized = img.resize((base_width, new_height), Image.Resampling.LANCZOS)
                        img_bytes = img_resized.tobytes('raw', 'RGB')
                        qimg = QImage(img_bytes, base_width, new_height, QImage.Format.Format_RGB888)
                        pixmap = QPixmap.fromImage(qimg)
                        self.signals.thumb_ready.emit(self.file_path, pixmap, aspect)
                        self._save_thumbnail_cache(qimg, video_w or width, video_h or height)
                        
                        # Metadata
                        dur_str = f"{duration_sec//60}:{duration_sec%60:02d}"
                        meta = f"{video_w or width}x{video_h or height} • {dur_str}"
                        self.signals.meta_ready.emit(self.file_path, meta)
                except Exception as e:
                    self.signals.error.emit(self.file_path, str(e))
            
            # PDF/EPUB/MOBI/AZW3 thumbnail (Robust Overhaul)
            elif ext in {'.pdf', '.epub', '.mobi', '.azw3'}:
                pdfium_error = None
                pymupdf_error = None
                
                try:
                    # PDF PRIMARY: pypdfium2 (High Fidelity)
                    if ext == '.pdf':
                        try:
                            import pypdfium2 as pdfium  # type: ignore[reportMissingImports]
                            from PIL import Image
                            import platform
                            
                            # Check if file exists and is readable
                            if not os.path.exists(self.file_path):
                                raise FileNotFoundError(f"PDF file not found: {self.file_path}")
                            if not os.access(self.file_path, os.R_OK):
                                raise PermissionError(f"PDF file not readable: {self.file_path}")
                            
                            pdf = pdfium.PdfDocument(self.file_path)
                            if len(pdf) == 0:
                                pdf.close()
                                raise ValueError("PDF has no pages")
                            
                            base_width = min(self.max_width, 512)
                            page = pdf[0]
                            try:
                                page_width, _page_height = page.get_size()
                                render_scale = max(0.25, min(2.0, base_width / page_width)) if page_width else 1.0
                            except Exception:
                                render_scale = 1.0
                            bitmap = page.render(scale=render_scale, rotation=0)
                            pil_image = bitmap.to_pil()
                            if pil_image.mode != 'RGB':
                                pil_image = pil_image.convert('RGB')
                            width, height = pil_image.size
                            aspect = width / height
                            scale = base_width / width
                            new_height = int(height * scale)
                            img_resized = pil_image.resize((base_width, new_height), Image.Resampling.LANCZOS)
                            img_bytes = img_resized.tobytes('raw', 'RGB')
                            qimg = QImage(img_bytes, base_width, new_height, QImage.Format.Format_RGB888)
                            pixmap = QPixmap.fromImage(qimg)
                            self.signals.thumb_ready.emit(self.file_path, pixmap, aspect)
                            self.signals.meta_ready.emit(self.file_path, f"{len(pdf)} pages")
                            self._save_thumbnail_cache(qimg, width, height)
                            pdf.close()
                            return
                        except ImportError as e:
                            pdfium_error = f"pypdfium2 not installed: {e}"
                            logger.debug(f"DEBUG: pypdfium2 import failed: {e}")
                        except Exception as e:
                            import traceback
                            pdfium_error = f"pypdfium2 error: {e}"
                            logger.debug(f"DEBUG: pypdfium2 processing failed for {os.path.basename(self.file_path)}: {e}")
                            logger.debug(f"DEBUG: Traceback: {traceback.format_exc()}")

                    # DOCUMENT FALLBACK/PRIMARY: PyMuPDF (fitz)
                    try:
                        import fitz  # type: ignore[reportMissingImports] # PyMuPDF
                        from PIL import Image
                        import platform
                        
                        # Check if file exists and is readable
                        if not os.path.exists(self.file_path):
                            raise FileNotFoundError(f"Document file not found: {self.file_path}")
                        if not os.access(self.file_path, os.R_OK):
                            raise PermissionError(f"Document file not readable: {self.file_path}")
                        
                        doc = fitz.open(self.file_path)
                        if doc.page_count == 0:
                            doc.close()
                            raise ValueError("Document has no pages")
                        
                        base_width = min(self.max_width, 512)
                        page = doc.load_page(0)
                        page_width = float(page.rect.width) if page.rect.width else base_width
                        zoom = max(0.25, min(2.0, base_width / page_width))
                        pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
                        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                        width, height = img.size
                        aspect = width / height
                        scale = base_width / width
                        new_height = int(height * scale)
                        img_resized = img.resize((base_width, new_height), Image.Resampling.LANCZOS)
                        img_bytes = img_resized.tobytes('raw', 'RGB')
                        qimg = QImage(img_bytes, base_width, new_height, QImage.Format.Format_RGB888)
                        pixmap = QPixmap.fromImage(qimg)
                        self.signals.thumb_ready.emit(self.file_path, pixmap, aspect)
                        
                        meta = "Ebook"
                        if ext == '.pdf': meta = f"{doc.page_count} pages"
                        elif ext == '.epub': meta = "Ebook (EPUB)"
                        elif ext == '.mobi': meta = "Ebook (MOBI)"
                        elif ext == '.azw3': meta = "Ebook (AZW3)"
                        self.signals.meta_ready.emit(self.file_path, meta)
                        self._save_thumbnail_cache(qimg, width, height)
                        doc.close()
                        return
                    except ImportError as e:
                        pymupdf_error = f"PyMuPDF not installed: {e}"
                        logger.debug(f"DEBUG: PyMuPDF import failed: {e}")
                    except Exception as e:
                        import traceback
                        pymupdf_error = f"PyMuPDF error: {e}"
                        logger.debug(f"DEBUG: PyMuPDF processing failed for {os.path.basename(self.file_path)}: {e}")
                        logger.debug(f"DEBUG: Traceback: {traceback.format_exc()}")

                    # EPUB SPECIAL: Deep Manifest Parsing (Last Resort if fitz fails)
                    epub_fallback_success = False
                    if ext == '.epub':
                        import zipfile
                        import xml.etree.ElementTree as ET
                        from PIL import Image
                        cover_href = None  # Initialize to avoid UnboundLocalError
                        
                        try:
                            with zipfile.ZipFile(self.file_path) as z:
                                # 1. Find the .opf file
                                with z.open('META-INF/container.xml') as f:
                                    tree = ET.parse(f)
                                    opf_path = tree.find('.//{*}rootfile').get('full-path')
                                
                                # 2. Parse manifest for cover
                                opf_dir = os.path.dirname(opf_path)
                                with z.open(opf_path) as f:
                                    opf_tree = ET.parse(f)
                                    opf_root = opf_tree.getroot()
                                    ns = {'o': 'http://www.idpf.org/2007/opf', 'dc': 'http://purl.org/dc/elements/1.1/'}
                                    
                                    # Method A: item with properties="cover-image" (EPUB 3)
                                    for item in opf_root.findall('.//o:item[@properties="cover-image"]', ns):
                                        cover_href = item.get('href')
                                        if cover_href:
                                            break
                                    
                                    # Method B: meta name="cover" (EPUB 2) - only if Method A didn't find anything
                                    if not cover_href:
                                        meta_cover = opf_root.find('.//o:meta[@name="cover"]', ns)
                                        if meta_cover is not None:
                                            cover_id = meta_cover.get('content')
                                            if cover_id:
                                                item = opf_root.find(f'.//o:item[@id="{cover_id}"]', ns)
                                                if item is not None:
                                                    cover_href = item.get('href')

                                if cover_href:
                                    cover_full = os.path.join(opf_dir, cover_href).replace('\\', '/')
                                    with z.open(cover_full) as img_file:
                                        img = Image.open(img_file)
                                        if img.mode in ('RGBA', 'P'):
                                            img = img.convert('RGB')
                                        width, height = img.size
                                        aspect = width / height
                                        base_width = min(self.max_width, 512)
                                        scale = base_width / width
                                        new_height = int(height * scale)
                                        img_resized = img.resize((base_width, new_height), Image.Resampling.LANCZOS)
                                        img_bytes = img_resized.tobytes('raw', 'RGB')
                                        qimg = QImage(img_bytes, base_width, new_height, QImage.Format.Format_RGB888)
                                        pixmap = QPixmap.fromImage(qimg)
                                        self.signals.thumb_ready.emit(self.file_path, pixmap, aspect)
                                        self.signals.meta_ready.emit(self.file_path, "Ebook (EPUB-M)")
                                        self._save_thumbnail_cache(qimg, width, height)
                                        epub_fallback_success = True
                                        return
                        except Exception as epub_error:
                            # If EPUB special parsing fails, log but don't fail yet
                            logger.debug(f"DEBUG: EPUB fallback parsing failed for {os.path.basename(self.file_path)}: {epub_error}")
                            epub_fallback_success = False
                    
                    # If both PDF libraries failed, emit error with helpful message
                    if ext == '.pdf' and pdfium_error and pymupdf_error:
                        import platform
                        system = platform.system()
                        install_cmd = "pip3" if system == "Darwin" else "pip"
                        error_msg = f"PDF thumbnail failed. Both libraries failed:\n  pypdfium2: {pdfium_error}\n  PyMuPDF: {pymupdf_error}\n\nInstall one of them:\n  {install_cmd} install pypdfium2\n  or\n  {install_cmd} install PyMuPDF"
                        logger.debug(f"DEBUG: PDF thumbnail error for {os.path.basename(self.file_path)}: {error_msg}")
                        self.signals.error.emit(self.file_path, error_msg)
                    elif ext == '.epub' and pymupdf_error and not epub_fallback_success:
                        # EPUB: Only show error if both PyMuPDF and fallback parsing failed
                        import platform
                        system = platform.system()
                        install_cmd = "pip3" if system == "Darwin" else "pip"
                        error_msg = f"EPUB thumbnail failed.\n\nTo fix this, install PyMuPDF:\n  {install_cmd} install PyMuPDF\n\nError details: {pymupdf_error}\n\nNote: Some EPUB files may work without PyMuPDF if they contain cover images in the correct format."
                        logger.debug(f"DEBUG: EPUB thumbnail error for {os.path.basename(self.file_path)}: {error_msg}")
                        self.signals.error.emit(self.file_path, error_msg)
                    elif ext in {'.mobi', '.azw3'} and pymupdf_error:
                        # MOBI/AZW3: Require PyMuPDF (no fallback)
                        import platform
                        system = platform.system()
                        install_cmd = "pip3" if system == "Darwin" else "pip"
                        error_msg = f"Ebook thumbnail failed. Install PyMuPDF:\n  {install_cmd} install PyMuPDF\n\nError: {pymupdf_error}"
                        logger.debug(f"DEBUG: Ebook thumbnail error for {os.path.basename(self.file_path)}: {error_msg}")
                        self.signals.error.emit(self.file_path, error_msg)

                except Exception as e:
                    import traceback
                    error_msg = f"Doc error: {e}"
                    logger.debug(f"DEBUG: PDF/EPUB thumbnail error for {os.path.basename(self.file_path)}: {error_msg}")
                    logger.debug("%s", traceback.format_exc())
                    self.signals.error.emit(self.file_path, error_msg)
            
            # Audio thumbnail (Album Art via Mutagen)
            elif ext in {'.mp3', '.flac', '.m4a', '.aac', '.ogg', '.wma', '.opus', '.alac', '.ape', '.aiff'}:
                try:
                    try:
                        import mutagen  # type: ignore[reportMissingImports]
                        from mutagen.mp3 import MP3  # type: ignore[reportMissingImports]
                        from mutagen.flac import FLAC  # type: ignore[reportMissingImports]
                        from mutagen.mp4 import MP4  # type: ignore[reportMissingImports]
                        from mutagen.oggvorbis import OggVorbis  # type: ignore[reportMissingImports]
                        from mutagen.oggopus import OggOpus  # type: ignore[reportMissingImports]
                    except ImportError:
                        # No thumbnail, but we can still emit some basic info if we want
                        # For now, just exit if mutagen isn't there
                        return
                    
                    audio = mutagen.File(self.file_path)
                    if audio is None:
                        return
                    
                    img_data = None
                    
                    # Extract album art for various formats
                    if ext == '.mp3' and audio.tags:
                        # MP3: Look for APIC frame
                        for tag in audio.tags.values():
                            if hasattr(tag, 'getID') and tag.getID() == 'APIC':
                                img_data = tag.data
                                break
                    elif ext == '.flac' and hasattr(audio, 'pictures') and audio.pictures:
                        # FLAC: Use pictures attribute
                        img_data = audio.pictures[0].data
                    elif ext in {'.m4a', '.aac', '.alac'} and audio.tags:
                        # MP4/M4A/AAC/ALAC: Look for 'covr' tag
                        if 'covr' in audio.tags:
                            img_data = audio.tags['covr'][0]
                    elif ext == '.ogg' and hasattr(audio, 'pictures') and audio.pictures:
                        # OGG Vorbis: Use pictures attribute
                        img_data = audio.pictures[0].data
                    elif ext == '.opus' and hasattr(audio, 'pictures') and audio.pictures:
                        # OGG Opus: Use pictures attribute
                        img_data = audio.pictures[0].data
                    elif ext == '.ape' and audio.tags:
                        # APE: Look for 'COVER ART (FRONT)' or 'Cover Art (Front)'
                        for key in audio.tags.keys():
                            if 'cover' in key.lower() or 'art' in key.lower():
                                img_data = audio.tags[key][0].value
                                break
                    
                    if img_data:
                        from PIL import Image
                        import io
                        try:
                            img = Image.open(io.BytesIO(img_data))
                            if img.mode in ('RGBA', 'P'):
                                img = img.convert('RGB')
                            width, height = img.size
                            aspect = width / height
                            base_width = min(self.max_width, 512)
                            scale = base_width / width
                            new_height = int(height * scale)
                            img_resized = img.resize((base_width, new_height), Image.Resampling.LANCZOS)
                            img_bytes = img_resized.tobytes('raw', 'RGB')
                            qimg = QImage(img_bytes, base_width, new_height, QImage.Format.Format_RGB888)
                            pixmap = QPixmap.fromImage(qimg)
                            self.signals.thumb_ready.emit(self.file_path, pixmap, aspect)
                            self._save_thumbnail_cache(qimg, width, height)
                        except Exception as img_error:
                            logger.debug(f"DEBUG: Failed to process album art image for {os.path.basename(self.file_path)}: {img_error}")
                    
                    # Metadata (Artist - Album, Duration)
                    try:
                        info = audio.info
                        duration = int(info.length) if info and hasattr(info, 'length') else 0
                        dur_str = f"{duration//60}:{duration%60:02d}" if duration > 0 else "0:00"
                    except Exception:
                        dur_str = "0:00"
                    
                    artist = "Unknown Artist"
                    album = "Unknown Album"
                    
                    if audio.tags:
                        try:
                            if ext == '.mp3':
                                # ID3v2 tags
                                artist_tag = audio.tags.get('TPE1') or audio.tags.get('TPE2')
                                album_tag = audio.tags.get('TALB')
                                if artist_tag:
                                    artist = str(artist_tag[0]) if isinstance(artist_tag, list) else str(artist_tag)
                                if album_tag:
                                    album = str(album_tag[0]) if isinstance(album_tag, list) else str(album_tag)
                            elif ext == '.flac':
                                # Vorbis comments
                                artist = ", ".join(audio.tags.get('artist', ['Unknown Artist']))
                                album = ", ".join(audio.tags.get('album', ['Unknown Album']))
                            elif ext in {'.m4a', '.aac', '.alac'}:
                                # MP4 tags
                                artist_tag = audio.tags.get('\xa9ART')
                                album_tag = audio.tags.get('\xa9alb')
                                if artist_tag:
                                    artist = ", ".join(artist_tag) if isinstance(artist_tag, list) else str(artist_tag)
                                if album_tag:
                                    album = ", ".join(album_tag) if isinstance(album_tag, list) else str(album_tag)
                            elif ext in {'.ogg', '.opus'}:
                                # Vorbis comments
                                artist = ", ".join(audio.tags.get('artist', ['Unknown Artist']))
                                album = ", ".join(audio.tags.get('album', ['Unknown Album']))
                            elif ext == '.ape':
                                # APE tags
                                artist_tag = audio.tags.get('Artist')
                                album_tag = audio.tags.get('Album')
                                if artist_tag:
                                    artist = str(artist_tag[0]) if isinstance(artist_tag, list) else str(artist_tag)
                                if album_tag:
                                    album = str(album_tag[0]) if isinstance(album_tag, list) else str(album_tag)
                        except Exception as tag_error:
                            logger.debug(f"DEBUG: Failed to extract tags for {os.path.basename(self.file_path)}: {tag_error}")
                    
                    meta = f"{artist} - {album} • {dur_str}"
                    self.signals.meta_ready.emit(self.file_path, meta)
                    
                except Exception as e:
                    logger.debug(f"DEBUG: Audio thumbnail error for {os.path.basename(self.file_path)}: {e}", exc_info=True)
                    self.signals.error.emit(self.file_path, f"Audio error: {e}")
        
        except Exception as e:
            self.signals.error.emit(self.file_path, str(e))


# One shared frame per file so copies in a group can be compared side by side.
COMPARE_CARD_WIDTH = 216
COMPARE_THUMB_HEIGHT = 136
COMPARE_CARD_HEIGHT = 224
COMPARE_STRIP_HEIGHT = COMPARE_CARD_HEIGHT + 28
# One result row: header + compare strip + GroupWidget layout margins.
GROUP_SLOT_HEIGHT = 48 + COMPARE_STRIP_HEIGHT + 2
GROUP_VIEW_BUFFER = 3
GROUP_KEEP_BUFFER = 8


def _card_badge_rect(item_rect: QRect) -> QRect:
    """Delete chip painted at the top-left of a comparison card."""
    return QRect(item_rect.x() + 16, item_rect.y() + 16, 66, 24)


# Sorting or keep-selection past this many files reads the disk off the UI thread.
BACKGROUND_FILE_LIMIT = 300
PAGE_SIZE_OPTIONS = (25, 50, 100, 200)
DEFAULT_PAGE_SIZE = 100


class FileCardDelegate(QStyledItemDelegate):
    """Custom delegate for rendering file cards with thumbnails (masonry layout)."""
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.thumbnails: Dict[str, QPixmap] = {}
        self.aspect_ratios: Dict[str, float] = {}
        self.metadata: Dict[str, str] = {}
        self.selection_state: Dict[str, bool] = {}
        self.card_width = 300
        self.mutex = QMutex()
        # Default aspect for files without thumbnails yet
        self._default_aspects: Dict[str, float] = {}
        # Text scrolling state for hover effect
        self._hovered_path: Optional[str] = None
        self._name_scroll_offset: Dict[str, float] = {}  # path -> scroll offset
        self._dir_scroll_offset: Dict[str, float] = {}  # path -> scroll offset
        self._scroll_timers: Dict[str, QTimer] = {}  # path -> timer
        self._text_widths: Dict[str, Tuple[float, float]] = {}  # path -> (name_width, dir_width)
        self.new_paths: Set[str] = set()  # Joined a set that was reviewed before
        self._levels: Dict[Tuple[str, str], float] = {}  # (effect, path) -> 0..1
        self._level_animations: Dict[Tuple[str, str], QVariantAnimation] = {}
        self._scaled: Dict[str, Tuple[int, QSize, QPixmap]] = {}
        self._file_facts: Dict[str, Tuple[str, str]] = {}

    def _animate(self, effect: str, path: str, target: float, duration: int):
        """Ease one visual effect of one card toward a value."""
        key = (effect, path)
        running = self._level_animations.pop(key, None)
        if running is not None:
            running.stop()
            running.deleteLater()
        view = self.parent()
        start = self._levels.get(key, 0.0)
        duration = motion_ms(duration)
        if not duration or view is None or not view.isVisible() or start == target:
            self._levels[key] = target
            if view is not None:
                view.viewport().update()
            return
        animation = QVariantAnimation(self)
        animation.setDuration(duration)
        animation.setEasingCurve(QEasingCurve.Type.OutCubic)
        animation.setStartValue(float(start))
        animation.setEndValue(float(target))

        def step(value):
            self._levels[key] = float(value)
            view.viewport().update()

        animation.valueChanged.connect(step)
        self._level_animations[key] = animation
        animation.start()

    def _facts(self, path: str) -> Tuple[str, str]:
        """Size and date text, read once instead of on every repaint."""
        facts = self._file_facts.get(path)
        if facts is None:
            try:
                info = os.stat(path)
                facts = (
                    self._format_size(info.st_size),
                    time.strftime('%Y-%m-%d', time.localtime(info.st_mtime)),
                )
            except (OSError, ValueError):
                facts = ("", "")
            self._file_facts[path] = facts
        return facts
    
    def set_card_width(self, width: int):
        self.card_width = max(200, min(width, 500))
    
    def set_thumbnail(self, path: str, pixmap: QPixmap, aspect: float):
        self.mutex.lock()
        try:
            self.thumbnails[path] = pixmap
            self.aspect_ratios[path] = aspect
            self._default_aspects.pop(path, None)
        finally:
            self.mutex.unlock()
        self._levels[("photo", path)] = 0.0
        self._animate("photo", path, 1.0, 180)
    
    def set_metadata(self, path: str, meta: str):
        self.mutex.lock()
        try:
            self.metadata[path] = meta
        finally:
            self.mutex.unlock()
    
    def set_selection(self, path: str, selected: bool):
        self.mutex.lock()
        try:
            changed = self.selection_state.get(path, False) != selected
            self.selection_state[path] = selected
        finally:
            self.mutex.unlock()
        if changed:
            self._animate("marked", path, 1.0 if selected else 0.0, 160)
    
    def sizeHint(self, option: QStyleOptionViewItem, index: QModelIndex) -> QSize:
        """Return variable height based on aspect ratio (masonry effect)."""
        path = index.data(Qt.ItemDataRole.UserRole)
        if not path:
            return QSize(self.card_width, 200)
        
        self.mutex.lock()
        try:
            aspect = self.aspect_ratios.get(path)
            if aspect is None:
                # Try to infer from file type or use default
                ext = os.path.splitext(path)[1].lower()
                if ext in {'.jpg', '.jpeg', '.png', '.gif', '.bmp', '.tiff', '.tif', '.webp'}:
                    aspect = 1.0  # Default square-ish
                elif ext in {'.mp4', '.mkv', '.avi', '.mov', '.wmv', '.flv', '.webm', '.m4v'}:
                    aspect = 16.0 / 9.0  # Common video aspect
                else:
                    aspect = 1.0
                self._default_aspects[path] = aspect
            else:
                self._default_aspects.pop(path, None)
        finally:
            self.mutex.unlock()
        
        # Calculate height based on aspect ratio
        thumb_height = int(self.card_width / aspect) if aspect > 0 else self.card_width
        thumb_height = max(150, min(thumb_height, self.card_width * 3))
        
        # Add space for text/metadata (Material 3 spacing)
        text_height = 90
        total_height = thumb_height + text_height
        
        return QSize(self.card_width, total_height)
    
    def paint(self, painter: QPainter, option: QStyleOptionViewItem, index: QModelIndex):
        """Paint file card with thumbnail, metadata, and selection state."""
        path = index.data(Qt.ItemDataRole.UserRole)
        if not path:
            return
        
        rect = option.rect
        painter.save()
        
        # Selection state
        self.mutex.lock()
        try:
            selected = self.selection_state.get(path, False)
            thumb = self.thumbnails.get(path)
            aspect = self.aspect_ratios.get(path, 1.0)
            meta = self.metadata.get(path, "")
        finally:
            self.mutex.unlock()
        
        # Background: marking and hovering ease in instead of snapping
        border_radius = 12
        marked = self._levels.get(("marked", path), 1.0 if selected else 0.0)
        hover = self._levels.get(("hover", path), 0.0)
        card_rect = rect.adjusted(1, 1, -1, -1)
        fill = blend_colors(MD3_COLORS['surface'], MD3_COLORS['bg_subtle'], hover)
        fill = blend_colors(fill.name(), MD3_COLORS['error_container'], marked)
        edge = blend_colors(MD3_COLORS['surface_variant'], MD3_COLORS['primary'], hover)
        edge = blend_colors(edge.name(), MD3_COLORS['error'], marked)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setBrush(QBrush(fill))
        painter.setPen(QPen(edge, 1 + max(hover, marked)))
        painter.drawRoundedRect(card_rect, border_radius, border_radius)
        
        # Thumbnail (Material 3 rounded corners)
        # Use consistent padding (8px) for all sides
        padding = 8
        thumb_x = rect.x() + padding
        thumb_y = rect.y() + padding
        content_inset = max(0, thumb_x - card_rect.x())
        # Keep nested rounded corners optically parallel to the outer card.
        thumb_radius = max(0, border_radius - content_inset)
        thumb_height = int(self.card_width / aspect) if aspect > 0 else self.card_width
        thumb_height = max(150, min(thumb_height, self.card_width * 3))
        thumb_rect = QRect(thumb_x, thumb_y, self.card_width - (padding * 2), thumb_height)
        
        if thumb:
            # Create rounded thumbnail with full visibility
            cached = self._scaled.get(path)
            if cached is None or cached[0] != thumb.cacheKey() or cached[1] != thumb_rect.size():
                scaled = thumb.scaled(thumb_rect.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
                self._scaled[path] = (thumb.cacheKey(), thumb_rect.size(), scaled)
            else:
                scaled = cached[2]
            thumb_x = thumb_rect.x() + (thumb_rect.width() - scaled.width()) // 2
            # Align thumbnail to top of thumb_rect (no extra vertical spacing)
            thumb_y = thumb_rect.y()
            
            # Draw with rounded corners (card radius - padding)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            rounded_rect = QRect(thumb_x, thumb_y, scaled.width(), scaled.height())
            
            # Create a rounded rectangle path for clipping
            clip_path = QPainterPath()
            clip_path.addRoundedRect(rounded_rect, thumb_radius, thumb_radius)
            painter.setClipPath(clip_path)
            
            # Draw pixmap with rounded corners
            painter.setOpacity(self._levels.get(("photo", path), 1.0))
            painter.drawPixmap(rounded_rect, scaled)
            painter.setOpacity(1.0)
            painter.setClipping(False)
            
            # Draw subtle border around thumbnail
            painter.setPen(QPen(QColor(0, 0, 0, 20), 1))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRoundedRect(rounded_rect, thumb_radius, thumb_radius)
        else:
            # Placeholder (Material 3 surface variant)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setBrush(QBrush(QColor(MD3_COLORS['surface_variant'])))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawRoundedRect(thumb_rect, thumb_radius, thumb_radius)
            
            painter.setPen(QColor(MD3_COLORS['on_surface_variant']))
            font = QFont("Roboto", 10)
            font.setFamilies(["Roboto", "Segoe UI", "sans-serif"])
            painter.setFont(font)
            painter.drawText(thumb_rect, Qt.AlignmentFlag.AlignCenter, "Loading…")

        # The mark is written out, so it does not depend on seeing red.
        if marked > 0.01:
            badge = _card_badge_rect(rect)
            painter.setOpacity(marked)
            self._paint_badge(painter, badge, "Delete", MD3_COLORS['error'], MD3_COLORS['on_error'])
            painter.setOpacity(1.0)
        if path in self.new_paths:
            badge = QRect(rect.right() - 16 - 48, rect.y() + 16, 48, 24)
            self._paint_badge(painter, badge, "New", MD3_COLORS['primary'], MD3_COLORS['on_primary'])
        
        # Text/metadata (Material 3 Typography)
        # Use same padding (8px) for text area to align with thumbnail padding
        text_y = thumb_rect.y() + thumb_height + padding
        text_rect = QRect(rect.x() + padding, text_y, rect.width() - (padding * 2), rect.height() - (thumb_rect.y() + thumb_height + padding))
        
        name = os.path.basename(path)
        size_str, mtime_str = self._facts(path)
        
        parts = [p for p in [size_str, meta, mtime_str] if p]
        meta_text = " • ".join(parts)
        
        # Filename (Material 3 Title Medium) with scrolling
        painter.setPen(QColor(MD3_COLORS['on_surface']))  # Material 3 on-surface
        font = QFont("Roboto", 14, QFont.Weight.Medium)
        font.setFamilies(["Roboto", "Segoe UI", "sans-serif"])
        painter.setFont(font)
        name_rect = QRect(text_rect.x(), text_rect.y(), text_rect.width(), 22)
        
        # Calculate text width (always calculate, not just when hovering)
        fm = painter.fontMetrics()
        name_width = fm.horizontalAdvance(name)
        is_name_overflow = name_width > name_rect.width()
        
        # Store text width for scrolling calculation (always store)
        existing_dir_width = self._text_widths.get(path, (0, 0))[1]
        self._text_widths[path] = (name_width, existing_dir_width)
        
        # Get scroll offset if hovering
        name_offset = 0
        if is_name_overflow and path == self._hovered_path:
            name_offset = self._name_scroll_offset.get(path, 0)
            max_offset = max(0, name_width - name_rect.width() + 20)  # Add padding
            if name_offset > max_offset:
                name_offset = max_offset
            elif name_offset < 0:
                name_offset = 0
        
        # Draw filename with clipping and scrolling
        painter.save()
        painter.setClipRect(name_rect)
        if is_name_overflow and path == self._hovered_path:
            painter.drawText(name_rect.adjusted(-int(name_offset), 0, 0, 0), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop, name)
        else:
            painter.drawText(name_rect, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop,
                             fm.elidedText(name, Qt.TextElideMode.ElideMiddle, name_rect.width()))
        painter.restore()
        
        # Metadata (Material 3 Body Small)
        if meta_text:
            meta_rect = QRect(text_rect.x(), text_rect.y() + 28, text_rect.width(), 22)
            painter.setPen(QColor(MD3_COLORS['on_surface_variant']))  # Material 3 on-surface-variant
            font_body = QFont("Roboto", 12)
            font_body.setFamilies(["Roboto", "Segoe UI", "sans-serif"])
            painter.setFont(font_body)
            painter.drawText(meta_rect, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop, meta_text)
        
        # Directory (Material 3 Label Small) with scrolling
        dir_path = os.path.dirname(path)
        if dir_path:
            dir_rect = QRect(text_rect.x(), text_rect.y() + 52, text_rect.width(), 18)
            painter.setPen(QColor(MD3_COLORS['on_surface_variant']))
            font_label = QFont("Roboto", 11)
            font_label.setFamilies(["Roboto", "Segoe UI", "sans-serif"])
            painter.setFont(font_label)
            
            # Calculate text width (always calculate, not just when hovering)
            fm = painter.fontMetrics()
            dir_width = fm.horizontalAdvance(dir_path)
            is_dir_overflow = dir_width > dir_rect.width()
            
            # Store text width for scrolling calculation (always store)
            existing_name_width = self._text_widths.get(path, (0, 0))[0]
            self._text_widths[path] = (existing_name_width, dir_width)
            
            # Get scroll offset if hovering
            dir_offset = 0
            if is_dir_overflow and path == self._hovered_path:
                dir_offset = self._dir_scroll_offset.get(path, 0)
                max_offset = max(0, dir_width - dir_rect.width() + 20)  # Add padding
                if dir_offset > max_offset:
                    dir_offset = max_offset
                elif dir_offset < 0:
                    dir_offset = 0
            
            # Draw directory path with clipping and scrolling
            painter.save()
            painter.setClipRect(dir_rect)
            if is_dir_overflow and path == self._hovered_path:
                painter.drawText(dir_rect.adjusted(-int(dir_offset), 0, 0, 0), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop, dir_path)
            else:
                painter.drawText(dir_rect, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop,
                                 fm.elidedText(dir_path, Qt.TextElideMode.ElideMiddle, dir_rect.width()))
            painter.restore()
        
        painter.restore()
    
    def _paint_badge(self, painter, rect: QRect, text: str, fill: str, color: str):
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(fill))
        painter.drawRoundedRect(rect, 12, 12)
        font = QFont("Roboto")
        font.setFamilies(["Roboto", "Segoe UI", "sans-serif"])
        font.setPixelSize(12)
        font.setWeight(QFont.Weight.Bold)
        painter.setFont(font)
        painter.setPen(QColor(color))
        painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, text)

    def _format_size(self, size_bytes: int) -> str:
        """Format file size."""
        for unit in ['B', 'KB', 'MB', 'GB']:
            if size_bytes < 1024.0:
                return f"{size_bytes:.2f} {unit}"
            size_bytes /= 1024.0
        return f"{size_bytes:.2f} TB"
    
    def set_hovered_path(self, path: Optional[str], view):
        """Set the currently hovered path and start/stop scrolling animation.
        
        Logic:
        1. When name is completely displayed and user still mouse over: 
           Keep current scroll position, don't reset offset, don't start timer
        2. When mouse leaves: 
           Reset scroll offset to 0, trigger repaint to show beginning
        3. When name is not completely displayed and user hovers:
           Reset offset to 0, start scrolling animation from beginning
        """
        if path == self._hovered_path:
            return
        
        # Save previous path before changing _hovered_path
        prev_path = self._hovered_path
        
        # Stop previous scrolling timer (but keep offsets for now)
        if prev_path and prev_path in self._scroll_timers:
            timer = self._scroll_timers.pop(prev_path)
            timer.stop()
            timer.deleteLater()
        
        # Update hovered path
        self._hovered_path = path
        if prev_path:
            self._animate("hover", prev_path, 0.0, 140)
        if path:
            self._animate("hover", path, 1.0, 120)
        
        if path is None:
            # Case 2: Mouse left - reset scroll positions for the previous path
            if prev_path:
                # Always reset scroll offsets to 0 when mouse leaves
                self._name_scroll_offset[prev_path] = 0
                self._dir_scroll_offset[prev_path] = 0
                
                # Trigger repaint to reset visual position and show beginning of filename
                model = view.model()
                if model:
                    try:
                        for i in range(model.rowCount()):
                            idx = model.index(i)
                            if idx.data(Qt.ItemDataRole.UserRole) == prev_path:
                                view.update(idx)
                                break
                    except (AttributeError, RuntimeError):
                        pass
            return
        
        # Case 1 & 3: Mouse hovering over a path
        model = view.model()
        if model is None:
            return
        
        # Get text widths and display area width
        # name_rect.width() = card_width - 24 (accounting for padding on both sides)
        name_width, dir_width = self._text_widths.get(path, (0, 0))
        display_width = self.card_width - 24  # Actual display area width (name_rect.width())
        
        # Check if offsets already exist (might be from previous scroll)
        has_existing_offset = path in self._name_scroll_offset or path in self._dir_scroll_offset
        
        # Case 1: Text widths are known - check if text is completely displayed
        # Text is completely displayed when: name_width <= display_width
        # This means the last character is within the visible area (no scrolling needed)
        if name_width > 0 and dir_width > 0:
            name_fits = name_width <= display_width
            dir_fits = dir_width <= display_width
            
            if name_fits and dir_fits:
                # Both texts fit completely - keep current position, don't start timer
                # Don't reset offsets - they might be from a previous scroll to the end
                return
        
        # Case 3: Text needs scrolling or widths not calculated yet
        # If text widths are not calculated yet and offsets exist, don't reset them
        # Wait for width calculation in _update_scroll to decide if scrolling is needed
        if name_width > 0 and dir_width > 0:
            # Text widths are known - text needs scrolling
            # Only reset offsets if this is first time hovering (no offset exists)
            if path not in self._name_scroll_offset:
                self._name_scroll_offset[path] = 0
            if path not in self._dir_scroll_offset:
                self._dir_scroll_offset[path] = 0
        else:
            # Text widths not calculated yet
            # If offsets exist, don't reset them - text might be completely displayed
            # Only initialize if first time hovering
            if not has_existing_offset:
                self._name_scroll_offset[path] = 0
                self._dir_scroll_offset[path] = 0
            # If offsets exist, keep them and let _update_scroll decide after width calculation
        
        # Trigger initial repaint to calculate text widths (if not already calculated)
        try:
            for i in range(model.rowCount()):
                idx = model.index(i)
                if idx.data(Qt.ItemDataRole.UserRole) == path:
                    view.update(idx)
                    break
        except (AttributeError, RuntimeError):
            return
        
        # Start scrolling animation timer
        # _update_scroll will stop it if text is completely displayed
        timer = QTimer()
        timer.setSingleShot(False)
        timer.timeout.connect(lambda: self._update_scroll(path, view))
        timer.start(50)  # Update every 50ms
        self._scroll_timers[path] = timer
    
    def _update_scroll(self, path: str, view):
        """Update scroll position for hovered text.
        
        This is called by the timer when scrolling is active.
        It handles:
        - Waiting for text width calculation
        - Stopping timer if text is completely displayed (keep current position)
        - Continuing scroll animation if text needs scrolling
        """
        # Safety check
        if path != self._hovered_path:
            return
        
        model = view.model()
        if model is None:
            return
        
        # Get text widths and display area width
        # name_rect.width() = card_width - 24 (accounting for padding on both sides)
        name_width, dir_width = self._text_widths.get(path, (0, 0))
        display_width = self.card_width - 24  # Actual display area width (name_rect.width())
        
        # Wait for text width calculation
        if name_width == 0 and dir_width == 0:
            # Trigger repaint to calculate widths
            try:
                for i in range(model.rowCount()):
                    idx = model.index(i)
                    if idx.data(Qt.ItemDataRole.UserRole) == path:
                        view.update(idx)
                        break
            except (AttributeError, RuntimeError):
                pass
            return
        
        # Check if scrolling is needed
        # Text is completely displayed when: name_width <= display_width
        # This means the last character is within the visible area (no scrolling needed)
        name_fits = name_width <= display_width
        dir_fits = dir_width <= display_width
        
        # If text is completely displayed, stop timer but keep current position
        if name_fits and dir_fits:
            if path in self._scroll_timers:
                timer = self._scroll_timers.pop(path)
                timer.stop()
                timer.deleteLater()
            # Don't reset offsets - keep current position
            return
        
        # Continue scrolling animation
        needs_update = False
        should_stop_timer = False
        
        # Update name scroll
        # name_needs_scroll means name_width > display_width
        if not name_fits:
            current_offset = self._name_scroll_offset.get(path, 0)
            # When the last character is visible: current_offset >= (name_width - display_width)
            # At this point, the last character is at or before the right edge of visible area
            min_offset_to_show_end = name_width - display_width
            
            if current_offset >= min_offset_to_show_end:
                # Last character is already visible - stop scrolling for name, keep current position
                # Don't reset to 0, just stop updating
                pass  # Keep current offset
            else:
                # Scroll forward until last character is visible
                self._name_scroll_offset[path] = current_offset + 2
                needs_update = True
        
        # Update dir scroll
        # dir_needs_scroll means dir_width > display_width
        if not dir_fits:
            current_offset = self._dir_scroll_offset.get(path, 0)
            # When the last character is visible: current_offset >= (dir_width - display_width)
            min_offset_to_show_end = dir_width - display_width
            
            if current_offset >= min_offset_to_show_end:
                # Last character is already visible - stop scrolling for dir, keep current position
                # Don't reset to 0, just stop updating
                pass  # Keep current offset
            else:
                # Scroll forward until last character is visible
                self._dir_scroll_offset[path] = current_offset + 2
                needs_update = True
        
        # Check if both texts have reached the end (last character visible)
        # If so, stop the timer but keep current positions
        name_at_end = name_fits or (not name_fits and self._name_scroll_offset.get(path, 0) >= (name_width - display_width))
        dir_at_end = dir_fits or (not dir_fits and self._dir_scroll_offset.get(path, 0) >= (dir_width - display_width))
        
        if name_at_end and dir_at_end:
            # Both texts have reached the end - stop timer, keep positions
            if path in self._scroll_timers:
                timer = self._scroll_timers.pop(path)
                timer.stop()
                timer.deleteLater()
            return
        
        # Trigger repaint if scroll position changed
        if needs_update:
            try:
                for i in range(model.rowCount()):
                    idx = model.index(i)
                    if idx.data(Qt.ItemDataRole.UserRole) == path:
                        view.update(idx)
                        break
            except (AttributeError, RuntimeError):
                pass



class FileListModel(QAbstractListModel):
    """Model for file list in a group."""
    
    def __init__(self, files: List[str], parent=None):
        super().__init__(parent)
        self._files = files or []
    
    def rowCount(self, parent: QModelIndex = None) -> int:
        # For list models, return 0 if parent is valid (no children)
        if parent is None:
            parent = QModelIndex()
        # Check if parent is valid without calling isValid() to avoid recursion
        # In PySide6, an invalid QModelIndex has row() == -1 and column() == -1
        if parent.row() >= 0 or parent.column() >= 0:
            return 0
        return len(self._files)
    
    def data(self, index: QModelIndex, role: int = Qt.ItemDataRole.DisplayRole):
        if not index.isValid():
            return None
        
        path = self._files[index.row()]
        
        if role == Qt.ItemDataRole.UserRole:
            return path
        if role == Qt.ItemDataRole.ToolTipRole:
            return path
        
        return None

    def paths(self) -> List[str]:
        return list(self._files)

    def set_files(self, files: List[str]) -> None:
        """Replace the visible cards. The group still remembers every path."""
        self.beginResetModel()
        self._files = list(files)
        self.endResetModel()
    
    def flags(self, index: QModelIndex) -> Qt.ItemFlag:
        if not index.isValid():
            return Qt.ItemFlag.NoItemFlags
        return Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable


class GroupWidget(QFrame):
    """One duplicate group, shown as a fixed-height horizontal comparison strip."""
    
    selection_changed = Signal(str, bool) # path, selected
    not_duplicates = Signal(str)  # group_id
    keep_group = Signal(str)  # group_id
    delete_group = Signal(str)  # group_id
    file_open = Signal(str)
    file_reveal = Signal(str)
    
    def __init__(self, group_id: str, files: List[str], group_index: int = 0, total_groups: int = 0, parent=None, new_files: Optional[List[str]] = None):
        super().__init__(parent)
        self.group_id = group_id
        self.files = files
        self._height_timer = QTimer(self)
        self._height_timer.setSingleShot(True)
        self._height_timer.setInterval(10)
        self._height_timer.timeout.connect(self._do_update_height)
        self._height_animation: Optional[QVariantAnimation] = None
        self.is_expanded = True
        
        layout = QVBoxLayout(self)
        layout.setContentsMargins(1, 1, 1, 1) # Minimal padding to let internal view fill
        layout.setSpacing(0)
        
        # Header
        self.header = QFrame()
        self.header.setObjectName("groupHeader")
        self.header.setFixedHeight(48)
        self._update_header_style()
        header_layout = QHBoxLayout(self.header)
        header_layout.setContentsMargins(16, 4, 16, 4)
        header_layout.setSpacing(12)
        
        self.toggle_btn = QPushButton("▾")
        self.toggle_btn.setFixedSize(32, 32)
        self.toggle_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.toggle_btn.setToolTip("Collapse or expand this group")
        self.toggle_btn.setStyleSheet(f"""
            QPushButton {{
                background-color: transparent;
                color: {MD3_COLORS['primary']};
                font-size: 16px;
                border: none;
                border-radius: 16px;
            }}
            QPushButton:hover {{ background-color: rgba(103, 80, 164, 0.1); }}
        """)
        self.toggle_btn.clicked.connect(self.toggle)
        header_layout.addWidget(self.toggle_btn)
        
        sizes = []
        for file_path in files:
            if os.path.exists(file_path):
                try:
                    sizes.append(os.path.getsize(file_path))
                except OSError:
                    pass
        total_size = sum(sizes)
        reclaim = total_size - max(sizes) if len(sizes) > 1 else 0
        size_str = self._format_size(total_size)
        reclaim_str = self._format_size(reclaim)
        count_label = f"{len(files)} files"
        self._title_details = f"{count_label}  ·  {size_str}"
        if reclaim > 0:
            self._title_details += f"  ·  {reclaim_str} to reclaim"
        if new_files:
            word = "file" if len(new_files) == 1 else "files"
            self._title_details += f"  ·  {len(new_files)} new {word} since you reviewed this set"
        title_text = self._title_details
        title = QLabel(title_text)
        title.setMinimumWidth(0)
        title.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        title.setStyleSheet(f"color: {MD3_COLORS['on_surface']}; background-color: transparent; font-size: 14px; font-weight: 500; font-family: 'Roboto', 'Segoe UI', sans-serif; border: none;")
        header_layout.addWidget(title, 1)
        self.title_label = title
        self.set_position(group_index, total_groups)
        
        header_layout.addStretch()

        self.keep_group_btn = self._header_button(
            "Keep all",
            "Mark every file in this group as Keep. The group stays here.",
            MD3_COLORS['primary'],
        )
        self.keep_group_btn.clicked.connect(lambda: self.keep_group.emit(self.group_id))
        header_layout.addWidget(self.keep_group_btn)

        self.delete_group_btn = self._header_button(
            "Delete all",
            "Mark every file in this group for deletion, including every copy.",
            MD3_COLORS['error'],
        )
        self.delete_group_btn.clicked.connect(lambda: self.delete_group.emit(self.group_id))
        header_layout.addWidget(self.delete_group_btn)

        self.not_duplicates_btn = self._header_button(
            "Not duplicates",
            "Hide this group and skip the same files on later scans. Undo hide brings the last one back.",
            MD3_COLORS['primary'],
        )
        self.not_duplicates_btn.clicked.connect(lambda: self.not_duplicates.emit(self.group_id))
        header_layout.addWidget(self.not_duplicates_btn)
        
        layout.addWidget(self.header)

        # Same gallery GitHub used for comparison: cards wrap, and each photo
        # keeps its own aspect ratio so the copies can be judged side by side.
        self.list_view = QListView()
        self.list_view.setViewMode(QListView.ViewMode.IconMode)
        self.list_view.setResizeMode(QListView.ResizeMode.Adjust)
        self.list_view.setSpacing(12)
        self.list_view.setUniformItemSizes(False)
        self.list_view.setFlow(QListView.Flow.LeftToRight)
        self.list_view.setWrapping(True)
        self.list_view.setGridSize(QSize())
        self.list_view.setMovement(QListView.Movement.Static)
        self.list_view.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.list_view.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.list_view.setFrameShape(QFrame.Shape.NoFrame)
        self.list_view.setCursor(Qt.CursorShape.PointingHandCursor)
        self.list_view.setStyleSheet("background-color: transparent;")
        
        self.delegate = FileCardDelegate(self.list_view)
        self.delegate.new_paths = set(new_files or [])
        self.delegate.set_card_width(320)
        self.list_view.setItemDelegate(self.delegate)
        
        # Set model first before any operations that might trigger events
        self.model = FileListModel(files)
        self.list_view.setModel(self.model)
        
        # Auto-expand height
        self.model.layoutChanged.connect(self._update_height)
        self.model.dataChanged.connect(self._update_height)
        
        self.list_view.clicked.connect(self._on_item_clicked)
        self.list_view.doubleClicked.connect(self._on_item_double_clicked)
        self.list_view.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.list_view.customContextMenuRequested.connect(self._on_card_menu)
        
        # Add to layout first to ensure widget is properly initialized
        layout.addWidget(self.list_view)
        
        # Enable mouse tracking for hover effects after widget is in layout
        # This ensures the viewport is fully initialized
        self.list_view.setMouseTracking(True)
        if self.list_view.viewport():
            self.list_view.viewport().setMouseTracking(True)
            self.list_view.viewport().installEventFilter(self)
        
        # MD3 Card styling
        self.setStyleSheet(f"""
            GroupWidget {{
                background-color: {MD3_COLORS['surface']};
                border: 1px solid {MD3_COLORS['outline']};
                border-radius: 12px;
            }}
        """)

    def _header_button(self, text: str, tooltip: str, color: str) -> QPushButton:
        """Compact action on a group header."""
        button = QPushButton(text)
        button.setFixedHeight(32)
        button.setCursor(Qt.CursorShape.PointingHandCursor)
        button.setToolTip(tooltip)
        button.setStyleSheet(f"""
            QPushButton {{
                background-color: transparent;
                color: {color};
                font-size: 12px;
                font-weight: 600;
                font-family: 'Roboto', 'Segoe UI', sans-serif;
                padding: 0 12px;
                border: 1px solid {color};
                border-radius: 16px;
            }}
            QPushButton:hover {{ background-color: rgba(208, 188, 255, 0.14); }}
            QPushButton:pressed {{ background-color: rgba(208, 188, 255, 0.28); }}
            QPushButton:focus {{ border: 2px solid {color}; }}
        """)
        return button

    def set_position(self, group_index: int, total_groups: int):
        """Renumber the header when a group above this one goes away."""
        prefix = f"Group {group_index + 1} of {total_groups}  ·  " if total_groups > 0 else ""
        self.title_label.setText(prefix + self._title_details)

    def _glide_height(self, target_widget, start: int, end: int, finished: Callable[[], None]):
        """Animate a fixed height, then run the final layout step."""
        if self._height_animation is not None:
            self._height_animation.stop()
            self._height_animation = None
        duration = motion_ms(180)
        if not duration or not self.isVisible():
            target_widget.setFixedHeight(end)
            finished()
            return
        animation = QVariantAnimation(self)
        animation.setDuration(duration)
        animation.setEasingCurve(QEasingCurve.Type.OutCubic)
        animation.setStartValue(start)
        animation.setEndValue(end)
        animation.valueChanged.connect(lambda value: target_widget.setFixedHeight(int(value)))

        def done():
            self._height_animation = None
            finished()

        animation.finished.connect(done)
        self._height_animation = animation
        animation.start()

    def collapse_away(self, finished: Callable[[], None]):
        """Fold the whole group up before it is removed."""
        self.setEnabled(False)
        self._height_timer.stop()
        self.is_expanded = False
        self._glide_height(self, self.height(), 0, finished)
        
    def _update_height(self):
        """Size the gallery to the wrapped cards, the way the GitHub comparison did."""
        if not self.is_expanded:
            self.list_view.setFixedHeight(0)
            return
        # Thumbnails arrive in bursts. One pending timer lays the group out once.
        if self._height_animation is None:
            self._height_timer.start()

    def _do_update_height(self):
        try:
            if not self.isVisible() or not self.is_expanded:
                return
            count = self.model.rowCount()
        except RuntimeError:
            return
        if count == 0:
            self.list_view.setFixedHeight(0)
            return
        self.list_view.setFixedHeight(self._content_height())
        self.updateGeometry()

    def _content_height(self) -> int:
        self.list_view.doItemsLayout()
        bottoms = [
            self.list_view.visualRect(self.model.index(row)).bottom()
            for row in range(self.model.rowCount())
        ]
        return max(100, max(bottoms, default=0) + 16)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._update_height()
    
    def _format_size(self, size_bytes: int) -> str:
        for unit in ['B', 'KB', 'MB', 'GB']:
            if size_bytes < 1024.0:
                return f"{size_bytes:.2f} {unit}"
            size_bytes /= 1024.0
        return f"{size_bytes:.2f} TB"
    
    def toggle(self):
        self.is_expanded = not self.is_expanded
        if self.is_expanded:
            self.toggle_btn.setText("▾")
            self.list_view.show()
            self._glide_height(self.list_view, 0, self._content_height(), self._update_height)
        else:
            self.toggle_btn.setText("▸")
            self._glide_height(self.list_view, self.list_view.height(), 0, self.list_view.hide)
        self._update_header_style()
    
    def _update_header_style(self):
        """Update header style with dynamic rounding based on expanded state."""
        bottom_radius = 0 if self.is_expanded else 11
        self.header.setStyleSheet(f"""
            QFrame#groupHeader {{
                background-color: {MD3_COLORS['bg_subtle']};
                border: none;
                border-top-left-radius: 11px;
                border-top-right-radius: 11px;
                border-bottom-left-radius: {bottom_radius}px;
                border-bottom-right-radius: {bottom_radius}px;
            }}
        """)

    def _on_item_entered(self, index: QModelIndex):
        """Handle mouse enter event for hover scrolling."""
        path = index.data(Qt.ItemDataRole.UserRole)
        if path:
            self.delegate.set_hovered_path(path, self.list_view)
    
    def eventFilter(self, obj, event):
        """Track which card is under the pointer."""
        if obj == self.list_view.viewport():
            # Check if model is available before accessing it
            if self.list_view.model() is None:
                return super().eventFilter(obj, event)
            
            if event.type() == QEvent.Type.MouseMove:
                try:
                    index = self.list_view.indexAt(event.pos())
                    if index.isValid():
                        path = index.data(Qt.ItemDataRole.UserRole)
                        if path:
                            self.delegate.set_hovered_path(path, self.list_view)
                    else:
                        self.delegate.set_hovered_path(None, self.list_view)
                except (AttributeError, RuntimeError):
                    return super().eventFilter(obj, event)
            elif event.type() == QEvent.Type.Leave:
                self.delegate.set_hovered_path(None, self.list_view)
        return super().eventFilter(obj, event)
    
    def _on_item_clicked(self, index: QModelIndex):
        path = index.data(Qt.ItemDataRole.UserRole)
        if path:
            current = self.delegate.selection_state.get(path, False)
            new_state = not current
            self.delegate.set_selection(path, new_state)
            self.list_view.update(index)
            self.selection_changed.emit(path, new_state)

    def _on_item_double_clicked(self, index: QModelIndex):
        path = index.data(Qt.ItemDataRole.UserRole)
        if path:
            self.file_open.emit(path)

    def _on_card_menu(self, pos):
        index = self.list_view.indexAt(pos)
        path = index.data(Qt.ItemDataRole.UserRole) if index.isValid() else None
        if not path:
            return
        menu = QMenu(self)
        open_action = menu.addAction("Open")
        reveal_action = menu.addAction("Show in folder")
        chosen = menu.exec(self.list_view.viewport().mapToGlobal(pos))
        if chosen is open_action:
            self.file_open.emit(path)
        elif chosen is reveal_action:
            self.file_reveal.emit(path)
    
    def set_selection(self, path: str, selected: bool):
        self.delegate.set_selection(path, selected)
        viewport = self.list_view.viewport() if self.list_view is not None else None
        if viewport is not None:
            viewport.update()

    def set_thumbnail(self, path: str, pixmap: QPixmap, aspect: float):
        # Check if widget is still valid before updating
        try:
            if not hasattr(self, 'list_view') or self.list_view is None:
                return
            # Check if the C++ object is still alive
            _ = self.list_view.objectName()  # This will raise RuntimeError if deleted
        except RuntimeError:
            # Widget has been deleted, ignore the update
            return
        
        # Use QMetaObject.invokeMethod to ensure this runs on the main thread if called directly
        # though signals already handle this.
        self.delegate.set_thumbnail(path, pixmap, aspect)
        try:
            self._update_height()
            for i in range(self.model.rowCount()):
                idx = self.model.index(i)
                if idx.data(Qt.ItemDataRole.UserRole) == path:
                    self.list_view.update(idx)
                    break
        except RuntimeError:
            # Widget was deleted during update, ignore
            pass
    
    def set_metadata(self, path: str, meta: str):
        # Check if widget is still valid before updating
        try:
            if not hasattr(self, 'list_view') or self.list_view is None:
                return
            # Check if the C++ object is still alive
            _ = self.list_view.objectName()  # This will raise RuntimeError if deleted
        except RuntimeError:
            # Widget has been deleted, ignore the update
            return
        
        self.delegate.set_metadata(path, meta)
        # Update view
        try:
            for i in range(self.model.rowCount()):
                idx = self.model.index(i)
                if idx.data(Qt.ItemDataRole.UserRole) == path:
                    self.list_view.update(idx)
                    break
        except RuntimeError:
            # Widget was deleted during update, ignore
            pass


class CustomDialog(QDialog):
    """Custom Material Design 3 styled dialog."""
    
    def __init__(self, parent=None, title="", message="", buttons=None):
        super().__init__(parent)
        self.setWindowTitle("CloneWiper")
        # Cross-platform window flags (MSWindowsFixedSizeDialogHint is Windows-only)
        import platform
        flags = Qt.WindowType.Dialog | Qt.WindowType.FramelessWindowHint
        if platform.system() == "Windows":
            flags |= Qt.WindowType.MSWindowsFixedSizeDialogHint
        self.setWindowFlags(flags)
        self.setModal(True)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        
        # Default buttons
        if buttons is None:
            buttons = ["OK"]
        
        self.setStyleSheet(f"""
            QDialog {{
                background-color: transparent;
            }}
            QFrame#dialogCard {{
                background-color: {MD3_COLORS['bg_subtle']};
                border: 2px solid {MD3_COLORS['outline']};
                border-radius: 12px;
            }}
        """)
        
        # Keep the native top-level dialog transparent; draw the visible rounded
        # surface in a child frame so square window corners do not show through.
        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        self.dialog_card = QFrame(self)
        self.dialog_card.setObjectName("dialogCard")
        root_layout.addWidget(self.dialog_card)

        layout = QVBoxLayout(self.dialog_card)
        layout.setContentsMargins(24, 20, 24, 20)
        layout.setSpacing(16)
        
        # Title
        title_label = QLabel(title)
        title_label.setStyleSheet(f"""
            QLabel {{
                color: {MD3_COLORS['on_surface']};
                font-size: 18px;
                font-weight: 600;
                font-family: 'Roboto', 'Segoe UI', sans-serif;
                text-align: center;
            }}
        """)
        title_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(title_label)
        
        # Message
        if message:
            message_label = QLabel(message.replace("\n", "<br>"))
            message_label.setStyleSheet(f"""
                QLabel {{
                    color: {MD3_COLORS['on_surface_variant']};
                    font-size: 13px;
                    font-family: 'Roboto', 'Segoe UI', sans-serif;
                    text-align: center;
                }}
            """)
            message_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            message_label.setWordWrap(True)
            # Enable HTML formatting
            message_label.setTextFormat(Qt.TextFormat.RichText)
            layout.addWidget(message_label)
        
        # Buttons
        button_layout = QHBoxLayout()
        button_layout.setSpacing(12)
        button_layout.addStretch()
        
        self.button_results = {}
        
        for i, button_text in enumerate(buttons):
            btn = QPushButton(button_text)
            btn.setFixedHeight(40)
            btn.setMinimumWidth(100)
            
            # Style buttons differently based on type
            if button_text.upper() in ["YES", "OK", "DELETE"]:
                # Primary/Error button
                if button_text.upper() == "DELETE":
                    bg_color = MD3_COLORS['error']
                    on_color = MD3_COLORS['on_error']
                    hover_color = MD3_COLORS['error']
                else:
                    bg_color = MD3_COLORS['primary']
                    on_color = MD3_COLORS['on_primary']
                    hover_color = MD3_COLORS['primary_container']
            else:
                # Secondary button (No, Cancel, etc.)
                bg_color = "transparent"
                on_color = MD3_COLORS['primary']
                hover_color = f"rgba(103, 80, 164, 0.08)"
            
            if button_text.upper() in ["YES", "OK", "DELETE"]:
                btn.setStyleSheet(f"""
                    QPushButton {{
                        background-color: {bg_color};
                        color: {on_color};
                        border: none;
                        border-radius: 20px;
                        padding: 8px 24px;
                        font-family: 'Roboto', 'Segoe UI', sans-serif;
                        font-size: 13px;
                        font-weight: 600;
                        min-width: 100px;
                    }}
                    QPushButton:hover {{
                        background-color: {hover_color};
                        opacity: 0.92;
                    }}
                    QPushButton:pressed {{
                        opacity: 0.8;
                    }}
                """)
            else:
                btn.setStyleSheet(f"""
                    QPushButton {{
                        background-color: {bg_color};
                        color: {on_color};
                        border: 1px solid {MD3_COLORS['outline']};
                        border-radius: 20px;
                        padding: 8px 24px;
                        font-family: 'Roboto', 'Segoe UI', sans-serif;
                        font-size: 13px;
                        font-weight: 500;
                        min-width: 100px;
                    }}
                    QPushButton:hover {{
                        background-color: {hover_color};
                        border-color: {MD3_COLORS['primary']};
                    }}
                    QPushButton:pressed {{
                        background-color: rgba(103, 80, 164, 0.12);
                    }}
                """)
            
            btn.clicked.connect(lambda checked, text=button_text: self._on_button_clicked(text))
            button_layout.addWidget(btn)
            self.button_results[button_text] = btn
        
        button_layout.addStretch()
        layout.addLayout(button_layout)
        
        # Set default button
        if buttons:
            default_text = buttons[0] if len(buttons) == 1 else (buttons[1] if len(buttons) > 1 and buttons[1].upper() in ("NO", "CANCEL") else buttons[0])
            if default_text in self.button_results:
                self.button_results[default_text].setDefault(True)
                self.button_results[default_text].setFocus()
        
        self.result_text = None
    
    def _on_button_clicked(self, button_text: str):
        """Handle button click."""
        self.result_text = button_text
        self.accept()
    
    def showEvent(self, event):
        """Center dialog on parent window when shown."""
        super().showEvent(event)
        if self.parent():
            parent_rect = self.parent().geometry()
            dialog_rect = self.geometry()
            x = parent_rect.x() + (parent_rect.width() - dialog_rect.width()) // 2
            y = parent_rect.y() + (parent_rect.height() - dialog_rect.height()) // 2
            self.move(x, y)
        else:
            # Center on screen if no parent
            app = QApplication.instance()
            if app and app.primaryScreen():
                screen = app.primaryScreen().geometry()
                dialog_rect = self.geometry()
                x = (screen.width() - dialog_rect.width()) // 2
                y = (screen.height() - dialog_rect.height()) // 2
                self.move(x, y)
    
    def exec(self) -> Optional[str]:
        """Execute dialog and return clicked button text."""
        super().exec()
        return self.result_text


class DragDropResultsWidget(QWidget):
    """Custom widget that supports drag and drop for folder selection."""
    
    folders_dropped = Signal(list)  # Emitted when folders are dropped (list of paths)
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAcceptDrops(True)
        self._drag_active = False
    
    def dragEnterEvent(self, event: QDragEnterEvent):
        """Handle drag enter event."""
        if event.mimeData().hasUrls():
            # Check if any URL is a directory
            urls = event.mimeData().urls()
            has_folder = any(url.isLocalFile() and os.path.isdir(url.toLocalFile()) for url in urls)
            if has_folder:
                event.acceptProposedAction()
                self._drag_active = True
                self.update()  # Trigger repaint for visual feedback
                return
        event.ignore()
    
    def dragLeaveEvent(self, event):
        """Handle drag leave event."""
        self._drag_active = False
        self.update()  # Trigger repaint to remove visual feedback
        super().dragLeaveEvent(event)
    
    def dropEvent(self, event: QDropEvent):
        """Handle drop event - supports multiple folders."""
        self._drag_active = False
        self.update()  # Trigger repaint to remove visual feedback
        
        if event.mimeData().hasUrls():
            urls = event.mimeData().urls()
            folders = []
            for url in urls:
                if url.isLocalFile():
                    path = url.toLocalFile()
                    if os.path.isdir(path):
                        # Normalize path
                        path = os.path.normpath(path)
                        folders.append(path)
            
            if folders:
                # Emit all folders at once
                self.folders_dropped.emit(folders)
                event.acceptProposedAction()
                return
        event.ignore()
    
    def paintEvent(self, event):
        """Paint event to show drag and drop visual feedback."""
        super().paintEvent(event)
        
        if self._drag_active:
            painter = QPainter(self)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            
            # Draw dashed border to indicate drop zone
            pen = QPen(QColor(MD3_COLORS['primary']), 2, Qt.PenStyle.DashLine)
            painter.setPen(pen)
            painter.setBrush(QBrush(QColor(MD3_COLORS['primary_container'] + '40')))  # Semi-transparent
            
            rect = self.rect().adjusted(10, 10, -10, -10)
            painter.drawRoundedRect(rect, 12, 12)
            
            # Draw text hint
            painter.setPen(QColor(MD3_COLORS['primary']))
            font = QFont("Roboto", 16, QFont.Weight.Medium)
            painter.setFont(font)
            text = "Drop folder(s) here to add to scan list"
            text_rect = painter.fontMetrics().boundingRect(text)
            text_x = (self.width() - text_rect.width()) // 2
            text_y = self.height() // 2
            painter.drawText(text_x, text_y, text)


class FlowLayout(QLayout):
    """Left-to-right layout that wraps, and pins the last actions to the right when they fit."""

    def __init__(self, parent=None, margin: int = 0, hspacing: int = 8, vspacing: int = 8, right_count: int = 0):
        super().__init__(parent)
        self._items = []
        self._hspace = hspacing
        self._vspace = vspacing
        self._right_count = right_count
        self.setContentsMargins(margin, margin, margin, margin)

    def addItem(self, item):
        self._items.append(item)

    def count(self):
        return len(self._items)

    def itemAt(self, index):
        if 0 <= index < len(self._items):
            return self._items[index]
        return None

    def takeAt(self, index):
        if 0 <= index < len(self._items):
            return self._items.pop(index)
        return None

    def expandingDirections(self):
        return Qt.Orientation(0)

    def hasHeightForWidth(self):
        return True

    def heightForWidth(self, width):
        return self._do_layout(QRect(0, 0, width, 0), test_only=True)

    def setGeometry(self, rect):
        super().setGeometry(rect)
        self._do_layout(rect, test_only=False)

    def sizeHint(self):
        return self.minimumSize()

    def minimumSize(self):
        size = QSize()
        for item in self._items:
            if item.isEmpty():
                continue
            size = size.expandedTo(item.minimumSize())
        margins = self.contentsMargins()
        size += QSize(margins.left() + margins.right(), margins.top() + margins.bottom())
        return size

    def _visible_items(self):
        return [item for item in self._items if not item.isEmpty()]

    def _do_layout(self, rect, test_only: bool) -> int:
        items = self._visible_items()
        margins = self.contentsMargins()
        if not items:
            return margins.top() + margins.bottom()
        hints = []
        for item in items:
            hint = item.sizeHint()
            minimum = item.minimumSize()
            hints.append(QSize(max(hint.width(), minimum.width()), max(hint.height(), minimum.height(), 40)))
        left = rect.x() + margins.left()
        top = rect.y() + margins.top()
        available = max(0, rect.width() - margins.left() - margins.right())
        right_edge = left + available
        total = sum(hint.width() for hint in hints) + self._hspace * max(0, len(items) - 1)
        split = max(0, len(items) - self._right_count) if self._right_count else len(items)
        head_items, head_hints = items[:split], hints[:split]
        tail_items, tail_hints = items[split:], hints[split:]

        x = left
        y = top
        line_height = 0

        def place(item, hint, pos_x, pos_y):
            if not test_only:
                item.setGeometry(QRect(pos_x, pos_y, hint.width(), hint.height()))

        for item, hint in zip(head_items, head_hints):
            if x > left and x + hint.width() > right_edge:
                x = left
                y += line_height + self._vspace
                line_height = 0
            place(item, hint, x, y)
            x += hint.width() + self._hspace
            line_height = max(line_height, hint.height())

        if tail_items:
            tail_width = sum(hint.width() for hint in tail_hints) + self._hspace * (len(tail_hints) - 1)
            tail_height = max(hint.height() for hint in tail_hints)
            if x > left and x + tail_width > right_edge:
                x = left
                y += line_height + self._vspace
                line_height = 0
            if x + tail_width <= right_edge:
                x = right_edge - tail_width
            place_x = x
            for item, hint in zip(tail_items, tail_hints):
                place(item, hint, place_x, y)
                place_x += hint.width() + self._hspace
            line_height = max(line_height, tail_height)

        if line_height == 0:
            return margins.top() + margins.bottom()
        return y + line_height + margins.bottom() - rect.y()


class CloneWiperApp(QMainWindow):
    """Main CloneWiper application window."""
    
    # Signals for thread-safe UI updates
    progress_updated = Signal(int, float)
    status_updated = Signal(int, str)
    results_ready = Signal(int, dict)
    _background_finished = Signal(int, object)
    _is_windows = sys.platform.startswith("win")
    _resize_border = 8
    _win_ht_values = {
        "HTNOWHERE": 0,
        "HTCLIENT": 1,
        "HTCAPTION": 2,
        "HTLEFT": 10,
        "HTRIGHT": 11,
        "HTTOP": 12,
        "HTTOPLEFT": 13,
        "HTTOPRIGHT": 14,
        "HTBOTTOM": 15,
        "HTBOTTOMLEFT": 16,
        "HTBOTTOMRIGHT": 17,
        "HTMAXBUTTON": 9,
    }
    
    def __init__(self):
        super().__init__()
        self.setWindowTitle("CloneWiper - Smart Duplicate Finder")
        self.setWindowFlags(Qt.WindowType.FramelessWindowHint)
        # Small enough for a quarter of the screen in Windows Snap
        self.setMinimumSize(640, 400)
        area = QApplication.primaryScreen().availableGeometry()
        width, height = min(1400, area.width() - 40), min(850, area.height() - 40)
        self.setGeometry(
            area.x() + (area.width() - width) // 2, area.y() + (area.height() - height) // 2,
            width, height,
        )
        self._snap_ready = False
        
        # Set window icon (taskbar / Alt+Tab)
        app_icon = _load_app_icon()
        if app_icon is not None:
            self.setWindowIcon(app_icon)
        
        # Resize state
        self._resize_edge_active = False
        self._resize_start_pos = None
        self._resize_start_geom = None
        self.setMouseTracking(True)
        
        # Rounded corners radius
        self._corner_radius = 12
        
        # Connect signals to slots
        self.progress_updated.connect(self._on_progress_slot)
        self.status_updated.connect(self._on_status_slot)
        self.results_ready.connect(self._on_results_slot)
        self._background_finished.connect(self._on_background_finished)
        self._bg_seq = 0
        self._bg_handlers: Dict[int, Callable] = {}
        self._sort_generation = 0
        self._quick_generation = 0
        
        # Engine
        self.engine = ScanEngine(
            progress_callback=self._on_progress,
            status_callback=self._on_status,
            results_callback=self._on_results
        )
        
        # State
        self.scan_paths: List[str] = []
        self.file_groups: Dict[str, List[str]] = {}
        self.file_groups_raw: Dict[str, List[str]] = {}
        self.selection_state: Dict[str, bool] = {}  # path -> should_delete
        self._quick_select_mode: Optional[str] = None
        self.current_page = 0
        self.groups_per_page = DEFAULT_PAGE_SIZE
        
        # Initialize file_groups to track scan state
        self.file_groups = None
        self.file_groups_raw = None

        # Persistent Thumbnail Cache
        self.persistent_cache = PersistentThumbnailCache()
        self._reviewed_groups = load_reviewed_groups()
        self._reviewed_skipped = 0
        self._review_index = ReviewIndex(self._reviewed_groups)
        # One entry per hide action: the groups it removed and the decisions it saved
        self._hidden_stack: List[Dict[str, list]] = []
        self._scan_generation = 0
        self._scan_active = False
        self._scroll_anchor: Optional[Tuple[str, int]] = None  # (group_id, scroll_value) for refresh restore
        
        # Thumbnail cache
        self.thumb_cache: Dict[str, QPixmap] = OrderedDict()
        self.thumb_cache_max = 1200
        self.thumb_aspects: Dict[str, float] = {}
        self.metadata_cache: Dict[str, str] = OrderedDict()
        self.metadata_cache_max = 4000
        self._group_widgets: Dict[str, GroupWidget] = {}  # group_id -> widget
        self._page_group_items: List[Tuple[str, List[str]]] = []
        self._page_group_offset = 0
        self._page_total_groups = 0
        self._hydrate_scheduled = False
        self._thumb_in_flight: Set[str] = set()
        
        # Thumbnail loading tracking
        self._pending_thumbnails: Dict[str, bool] = {}  # path -> is_loading
        self._thumbnail_total = 0
        self._thumbnail_loaded = 0
        
        # Thread pool for thumbnails
        self.thread_pool = QThreadPool()
        self.thread_pool.setMaxThreadCount(16)
        
        # Page token for stale detection
        self._thumb_page_token = 0.0
        
        # Settings for remembering last browse path and page size
        self.settings = QSettings("CloneWiper", "CloneWiper")
        self.groups_per_page = self._load_groups_per_page()
        
        self._setup_ui()
        
        # Don't auto-fill last browse path on app launch
    
    def _setup_ui(self):
        """Setup UI layout with Material Design 3."""
        # Define CenteredComboBox class early so it can be used throughout _setup_ui
        class CenteredComboBox(QComboBox):
            def paintEvent(self, event):
                # First, let the style draw the background and border
                opt = QStyleOptionComboBox()
                self.initStyleOption(opt)
                painter = QPainter(self)
                painter.setRenderHint(QPainter.RenderHint.Antialiasing)
                
                # Draw the combo box frame (background and border)
                self.style().drawComplexControl(QStyle.ComplexControl.CC_ComboBox, opt, painter, self)
                
                # Now draw centered text over the background
                text_rect = self.rect()
                # Account for padding (16px on each side)
                text_rect.adjust(16, 0, -16, 0)
                
                painter.setPen(QColor(MD3_COLORS['on_surface']))
                # Match exact font settings from other buttons: 13px, weight 500 (Medium)
                # Use pixel size instead of point size to match CSS font-size exactly
                # Get font from the widget's style to ensure consistency
                font = self.font()
                font.setFamilies(["Roboto", "Segoe UI", "sans-serif"])
                font.setPixelSize(13)  # Use pixel size to match CSS exactly
                font.setWeight(QFont.Weight.Medium)  # 500
                painter.setFont(font)
                
                current_text = self.currentText()
                painter.drawText(text_rect, Qt.AlignmentFlag.AlignCenter | Qt.AlignmentFlag.AlignVCenter, current_text)
        
        class CenteredComboDelegate(QStyledItemDelegate):
            def paint(self, painter, option, index):
                # Match exact font settings: 13px, weight 500 (Medium)
                font = QFont("Roboto", 13, QFont.Weight.Medium)
                font.setFamilies(["Roboto", "Segoe UI", "sans-serif"])
                painter.setFont(font)
                option.displayAlignment = Qt.AlignmentFlag.AlignCenter
                super().paint(painter, option, index)
        
        central = QWidget()
        self.setCentralWidget(central)
        central.setObjectName("centralWidget")
        # Set background color only to the central widget, not all children
        central.setStyleSheet(f"""
            QWidget#centralWidget {{
                background-color: {MD3_COLORS['surface']};
            }}
        """)
        self.main_layout = QVBoxLayout(central)
        self.main_layout.setContentsMargins(0, 0, 0, 0)
        self.main_layout.setSpacing(0)
        
        # Custom Title Bar
        self.custom_title_bar = CustomTitleBar(self)
        self.main_layout.addWidget(self.custom_title_bar)
        
        # Control panel (Material 3 Card) - Condensed to single row
        control_panel = QFrame()
        control_panel.setMinimumHeight(48) # Minimum height, can expand for folder list
        control_panel.setObjectName("controlPanel")
        control_panel.setStyleSheet(f"""
            QFrame#controlPanel {{
                background-color: {MD3_COLORS['bg_subtle']};
                border-bottom: 1px solid {MD3_COLORS['surface_variant']};
            }}
        """)
        control_layout = QHBoxLayout(control_panel)
        control_layout.setContentsMargins(20, 12, 20, 12)
        control_layout.setSpacing(12)
        
        # Path selection area (Condensed)
        path_container = QFrame()
        path_container.setStyleSheet("background-color: transparent;")
        path_hbox = QHBoxLayout(path_container)
        path_hbox.setContentsMargins(0, 0, 0, 0)
        path_hbox.setSpacing(12)
        
        self.path_label = QLabel("Folders")
        self.path_label.setStyleSheet(f"color: {MD3_COLORS['on_surface_variant']}; font-size: 13px; font-weight: 600; font-family: 'Roboto', 'Segoe UI', sans-serif;")
        
        # Path List Widget (With Scrollbar)
        self.path_list_widget = QListWidget()
        self.path_list_widget.setMinimumWidth(300)
        self.path_list_widget.setFixedHeight(36)
        self.path_list_widget.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.path_list_widget.setToolTip("Folders included in the next scan. Select one and press Delete to remove it.")
        self.path_list_widget.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.path_list_widget.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.path_list_widget.setStyleSheet(f"""
            QListWidget {{
                background-color: {MD3_COLORS['bg_tertiary']};
                border: 1px solid {MD3_COLORS['outline']};
                border-radius: 8px;
                color: {MD3_COLORS['on_surface']};
                font-size: 13px;
                outline: none;
                padding: 0px;
            }}
            QListWidget::item {{
                padding: 4px 8px;
                border-radius: 6px;
                margin: 2px;
                min-height: 28px;
            }}
            QListWidget::item:selected {{
                background-color: {MD3_COLORS['primary_container']};
                color: {MD3_COLORS['on_primary_container']};
            }}
            QScrollBar:vertical {{
                background-color: transparent;
                width: 8px;
            }}
            QScrollBar::handle:vertical {{
                background-color: {MD3_COLORS['surface_variant']};
                border-radius: 4px;
            }}
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
                height: 0px;
            }}
        """)
        # Auto-grow path list height
        self.path_list_widget.model().rowsInserted.connect(self._adjust_path_list_height)
        self.path_list_widget.model().rowsRemoved.connect(self._adjust_path_list_height)
        
        # Folder removal via row action, context menu, Delete, and Backspace.
        self.path_list_widget.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.path_list_widget.customContextMenuRequested.connect(self._show_path_context_menu)
        self.path_list_widget.keyPressEvent = self._path_list_key_press
        
        self.add_btn = QPushButton("Add folder")
        self.add_btn.setFixedHeight(36)
        self.add_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.add_btn.setToolTip("Choose a folder to scan")
        self.add_btn.setStyleSheet(f"""
            QPushButton {{
                background-color: {MD3_COLORS['primary_container']};
                color: {MD3_COLORS['on_primary_container']};
                font-size: 13px;
                font-weight: 600;
                border: 2px solid transparent;
                border-radius: 18px;
                padding: 0 16px;
            }}
            QPushButton:hover {{
                background-color: #EADDFF;
                color: #381E72;
            }}
            QPushButton:focus {{
                border: 2px solid {MD3_COLORS['primary']};
            }}
        """)
        self.add_btn.clicked.connect(self._browse_path)
        self._fit_add_folder_button()
        
        control_layout.addWidget(path_container)
        
        # Add stretch to push controls to the right
        control_layout.addStretch()
        
        # Hash Mode Selection (no label, centered text like other dropdowns)
        self.hash_mode_combo = QComboBox()
        self.hash_mode_combo.addItems([
            "Exact",
            "Similar",
            "Similar (recommended)",
            "Similar + visual",
            "Similar + visual (strict)",
            "Similar + AI",
        ])
        self._hash_mode_tips = [
            "MD5. Keeps only byte-for-byte identical files. Fastest, and the right choice for documents and audio.",
            "One perceptual hash. Also finds resized or recompressed photos, with more lookalikes.",
            "Four perceptual hashes have to mostly agree. Recommended balance of speed and accuracy.",
            "Perceptual hash, then an ORB feature check, so fewer lookalikes survive.",
            "Four-hash vote plus an ORB check. Strictest visual mode, and the slowest.",
            "Four-hash vote, then an SSCD copy-detection model confirms each pair. It does not search on its own. Uses the GPU when DirectML or CUDA is available. Needs onnxruntime and a one-time 98 MB model download.",
        ]
        self._hash_mode_details = [
            "Finds files that are byte-for-byte the same. Fastest, and the right choice for documents and audio.",
            "Finds resized or recompressed photos with one perceptual hash. More lookalikes than the recommended mode.",
            "Four perceptual hashes have to mostly agree. Best balance for a photo library.",
            "One perceptual hash, then an ORB feature check removes lookalikes.",
            "Four-hash vote, then an ORB feature check. Strictest visual mode, and the slowest.",
            "Four-hash vote first. An SSCD copy-detection model then confirms each candidate pair so lookalikes are dropped. This check needs the optional onnxruntime package and a one-time 98 MB model download.",
        ]
        self.hash_mode_combo.setCurrentIndex(2)  # Default to multi-algorithm
        self.hash_mode_combo.setFixedHeight(36)
        self.hash_mode_combo.setCursor(Qt.CursorShape.PointingHandCursor)
        self.hash_mode_combo.setToolTip(self._hash_mode_tips[2])
        for index, tip in enumerate(self._hash_mode_tips):
            self.hash_mode_combo.setItemData(index, tip, Qt.ItemDataRole.ToolTipRole)
        self.hash_mode_combo.currentIndexChanged.connect(self._on_hash_mode_changed)
        self.hash_mode_combo.setStyleSheet(f"""
            QComboBox {{
                background-color: {MD3_COLORS['bg_tertiary']};
                color: {MD3_COLORS['on_surface']};
                border: 1px solid {MD3_COLORS['outline']};
                border-radius: 8px;
                padding: 4px 28px 4px 12px;
                font-size: 13px;
                font-weight: 600;
            }}
            QComboBox:hover {{
                border-color: {MD3_COLORS['primary']};
            }}
            QComboBox::drop-down {{
                border: none;
                width: 20px;
            }}
            QComboBox QAbstractItemView {{
                background-color: {MD3_COLORS['bg_subtle']};
                color: {MD3_COLORS['on_surface']};
                border: 1px solid {MD3_COLORS['outline']};
                border-radius: 8px;
                selection-background-color: {MD3_COLORS['primary_container']};
                selection-color: {MD3_COLORS['on_primary_container']};
                font-size: 13px;
                font-weight: 500;
                padding: 4px;
            }}
            QComboBox QAbstractItemView::item {{
                padding: 8px 12px;
                border-radius: 4px;
                min-height: 22px;
            }}
        """)
        
        # Scan Button (Filled)
        self.scan_btn = QPushButton("Scan")
        self.scan_btn.setFixedHeight(36)
        self.scan_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.scan_btn.setToolTip("Scan the folders above for duplicates")
        self.scan_btn.setStyleSheet(f"""
            QPushButton {{
                background-color: {MD3_COLORS['primary']};
                color: {MD3_COLORS['on_primary']};
                font-size: 13px;
                font-weight: 700;
                border: none;
                border-radius: 18px;
                padding: 0 22px;
            }}
            QPushButton:hover {{
                background-color: #EADDFF;
                color: #381E72;
            }}
            QPushButton:focus {{
                border: 2px solid {MD3_COLORS['on_primary']};
            }}
            QPushButton:disabled {{
                background-color: {MD3_COLORS['surface_variant']};
                color: {MD3_COLORS['on_surface_variant']};
            }}
        """)
        self.scan_btn.clicked.connect(self._start_scanning)
        self.control_panel = control_panel
        self.control_layout = control_layout
        self.path_hbox = path_hbox
        self.main_layout.addWidget(control_panel)
        control_panel.setVisible(False)
        
        # Status bar (Material 3)
        status_bar = QFrame()
        self.status_bar = status_bar
        status_bar.setFixedHeight(36)
        status_bar.setVisible(False)
        status_bar.setStyleSheet(f"""
            QFrame {{
                background-color: {MD3_COLORS['bg_tertiary']};
                border: none;
            }}
        """)
        status_layout = QHBoxLayout(status_bar)
        status_layout.setContentsMargins(24, 0, 24, 0)
        status_layout.setSpacing(16)
        
        self.status_label = QLabel("")
        self.status_label.setStyleSheet(f"""
            color: {MD3_COLORS['on_surface']};
            font-size: 13px;
            font-weight: 500;
            font-family: 'Roboto', 'Segoe UI', sans-serif;
            padding: 0px;
        """)
        status_layout.addWidget(self.status_label)
        # Hide status label initially (will show during scanning/results)
        self.status_label.setVisible(False)
        
        status_layout.addStretch()
        
        # Progress bar removed from status bar (now in center of results area)
        
        self.main_layout.addWidget(status_bar)
        
        # Results area (scrollable) - Material 3
        self.scroll_area = QScrollArea()
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.scroll_area.setStyleSheet(f"""
            QScrollArea {{
                background-color: {MD3_COLORS['bg_tertiary']};
                border: none;
            }}
            QScrollBar:vertical {{
                background-color: transparent;
                width: 12px;
                margin: 0px;
            }}
            QScrollBar::handle:vertical {{
                background-color: {MD3_COLORS['surface_variant']};
                border-radius: 6px;
                min-height: 20px;
            }}
            QScrollBar::handle:vertical:hover {{
                background-color: {MD3_COLORS['outline']};
            }}
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
                height: 0px;
            }}
        """)
        
        # Create drag-and-drop enabled results container
        self.results_container = DragDropResultsWidget()
        self.results_container.setStyleSheet(f"background-color: {MD3_COLORS['bg_tertiary']};")
        self.results_container.folders_dropped.connect(self._on_folders_dropped)
        self.results_layout = QVBoxLayout(self.results_container)
        self.results_layout.setContentsMargins(24, 16, 24, 16)
        self.results_layout.setSpacing(16)
        
        # Center container for scanning progress and initial instruction
        self.center_progress_container = QWidget()
        center_layout = QVBoxLayout(self.center_progress_container)
        center_layout.setContentsMargins(24, 24, 24, 24)
        center_layout.setSpacing(16)
        center_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.setup_card = QFrame()
        self.setup_card.setObjectName("setupCard")
        self.setup_card.setMaximumWidth(600)
        self.setup_card.setStyleSheet(f"""
            QFrame#setupCard {{
                background-color: {MD3_COLORS['bg_subtle']};
                border: 1px solid {MD3_COLORS['surface_variant']};
                border-radius: 16px;
            }}
        """)
        setup_layout = QVBoxLayout(self.setup_card)
        setup_layout.setContentsMargins(28, 28, 28, 28)
        setup_layout.setSpacing(8)

        setup_title = QLabel("Find duplicate files")
        setup_title.setStyleSheet(f"""
            color: {MD3_COLORS['on_surface']};
            font-size: 28px;
            font-weight: 600;
            font-family: 'Roboto', 'Segoe UI', sans-serif;
            background: transparent;
            border: none;
        """)
        setup_layout.addWidget(setup_title)

        self.setup_subtitle = QLabel("Choose the folders to search and how close a match should be.")
        self.setup_subtitle.setWordWrap(True)
        self.setup_subtitle.setStyleSheet(f"""
            color: {MD3_COLORS['on_surface_variant']};
            font-size: 14px;
            font-family: 'Roboto', 'Segoe UI', sans-serif;
            background: transparent;
            border: none;
        """)
        setup_layout.addWidget(self.setup_subtitle)

        self.setup_notice = QLabel("")
        self.setup_notice.setWordWrap(True)
        self.setup_notice.setVisible(False)
        self.setup_notice.setStyleSheet(f"""
            color: {MD3_COLORS['on_surface']};
            font-size: 13px;
            font-weight: 600;
            font-family: 'Roboto', 'Segoe UI', sans-serif;
            background: transparent;
            border: none;
            padding-top: 8px;
        """)
        setup_layout.addWidget(self.setup_notice)
        setup_layout.addSpacing(12)

        folder_heading = QLabel("Folders")
        folder_heading.setStyleSheet(f"""
            color: {MD3_COLORS['on_surface']};
            font-size: 13px;
            font-weight: 700;
            font-family: 'Roboto', 'Segoe UI', sans-serif;
            background: transparent;
            border: none;
        """)
        setup_layout.addWidget(folder_heading)

        self.folder_empty_hint = QLabel("No folders yet. Add one, or drop a folder anywhere in this window.")
        self.folder_empty_hint.setWordWrap(True)
        self.folder_empty_hint.setStyleSheet(f"""
            color: {MD3_COLORS['on_surface_variant']};
            font-size: 13px;
            font-family: 'Roboto', 'Segoe UI', sans-serif;
            background: transparent;
            border: none;
        """)
        setup_layout.addWidget(self.folder_empty_hint)

        self.welcome_folder_layout = QVBoxLayout()
        self.welcome_folder_layout.setContentsMargins(0, 4, 0, 0)
        self.welcome_folder_layout.setSpacing(10)
        setup_layout.addLayout(self.welcome_folder_layout)
        setup_layout.addSpacing(16)

        mode_heading = QLabel("How to match")
        mode_heading.setStyleSheet(folder_heading.styleSheet())
        setup_layout.addWidget(mode_heading)

        self.welcome_mode_layout = QVBoxLayout()
        self.welcome_mode_layout.setContentsMargins(0, 4, 0, 0)
        self.welcome_mode_layout.setSpacing(8)
        setup_layout.addLayout(self.welcome_mode_layout)

        self.mode_hint = QLabel(self._hash_mode_details[2])
        self.mode_hint.setWordWrap(True)
        self.mode_hint.setStyleSheet(f"""
            color: {MD3_COLORS['on_surface_variant']};
            font-size: 13px;
            font-family: 'Roboto', 'Segoe UI', sans-serif;
            background: transparent;
            border: none;
            line-height: 1.4;
        """)
        self.welcome_mode_layout.addWidget(self.mode_hint)
        setup_layout.addSpacing(18)

        self.welcome_action_layout = QHBoxLayout()
        self.welcome_action_layout.setContentsMargins(0, 0, 0, 0)
        setup_layout.addLayout(self.welcome_action_layout)

        self.clear_hidden_btn = QPushButton("Show hidden groups next scan")
        self.clear_hidden_btn.setFixedHeight(36)
        self.clear_hidden_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.clear_hidden_btn.setToolTip("Forget groups marked Not duplicates so the next scan can show them again")
        self.clear_hidden_btn.setStyleSheet(f"""
            QPushButton {{
                background-color: transparent;
                color: {MD3_COLORS['primary']};
                font-size: 12px;
                font-weight: 600;
                border: none;
                text-align: left;
            }}
        """)
        self.clear_hidden_btn.clicked.connect(self._clear_reviewed_history)
        setup_layout.addWidget(self.clear_hidden_btn, 0, Qt.AlignmentFlag.AlignLeft)

        self.setup_undo_hide_btn = QPushButton("Undo last hide")
        self.setup_undo_hide_btn.setFixedHeight(36)
        self.setup_undo_hide_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setup_undo_hide_btn.setToolTip("Bring back the last group marked Not duplicates")
        self.setup_undo_hide_btn.setStyleSheet(self.clear_hidden_btn.styleSheet())
        self.setup_undo_hide_btn.clicked.connect(self._undo_last_hidden_group)
        setup_layout.addWidget(self.setup_undo_hide_btn, 0, Qt.AlignmentFlag.AlignLeft)
        self._refresh_hidden_actions()

        center_layout.addWidget(self.setup_card, 0, Qt.AlignmentFlag.AlignCenter)
        
        # Center status label for scanning progress
        self.center_status_label = QLabel()
        self.center_status_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        # Enable word wrapping for long status messages
        self.center_status_label.setWordWrap(True)
        # Enable HTML formatting
        self.center_status_label.setTextFormat(Qt.TextFormat.RichText)
        # Set width constraints to match progress bar and prevent overflow
        self.center_status_label.setMinimumWidth(600)
        self.center_status_label.setMaximumWidth(800)
        self.center_status_label.setStyleSheet(f"""
            QLabel {{
                color: {MD3_COLORS['on_surface']};
                font-family: 'Roboto', 'Segoe UI', sans-serif;
                padding: 0px;
            }}
        """)
        center_layout.addWidget(self.center_status_label, 0, Qt.AlignmentFlag.AlignCenter)
        self.center_status_label.setVisible(False)
        
        # Center progress bar (below status label, initially hidden)
        self.center_progress_bar = SmoothProgressBar()
        self.center_progress_bar.setFixedHeight(8)
        self.center_progress_bar.setMinimumWidth(600)
        self.center_progress_bar.setMaximumWidth(800)
        self.center_progress_bar.setTextVisible(False)
        self.center_progress_bar.setStyleSheet(f"""
            QProgressBar {{
                background-color: {MD3_COLORS['surface_variant']};
                border: none;
                border-radius: 4px;
                height: 8px;
            }}
            QProgressBar::chunk {{
                background-color: {MD3_COLORS['primary']};
                border-radius: 4px;
            }}
        """)
        center_layout.addWidget(self.center_progress_bar, 0, Qt.AlignmentFlag.AlignCenter)
        # Initially show the instruction (center_progress_container visible, progress bar hidden)
        self.center_progress_container.setVisible(True)
        self.center_progress_bar.setVisible(False)
        self._controls_compact = None
        self._set_scan_controls_compact(False)
        
        self.groups_container = QWidget()
        self.groups_container.setVisible(False)
        self.groups_layout = QVBoxLayout(self.groups_container)
        self.groups_layout.setContentsMargins(0, 0, 0, 0)
        self.groups_layout.setSpacing(16)
        
        # Add center container to results layout with stretch for vertical centering
        self.results_layout.addStretch()
        self.results_layout.addWidget(self.center_progress_container, 0, Qt.AlignmentFlag.AlignCenter)
        self.results_layout.addWidget(self.groups_container)
        self.results_layout.addStretch()
        
        self.scroll_area.setWidget(self.results_container)
        self.scroll_area.verticalScrollBar().valueChanged.connect(self._schedule_hydrate_visible_groups)
        self.main_layout.addWidget(self.scroll_area)
        
        # KEY: Apply stretch factors to prevent top widgets from vertical expansion
        self.main_layout.setStretch(0, 0) # Custom Title Bar
        self.main_layout.setStretch(1, 0) # Control Panel
        self.main_layout.setStretch(2, 0) # Status Bar
        self.main_layout.setStretch(3, 1) # Results Area (Grow)
        
        # Controls wrap onto extra rows as the window narrows, and stay one row when it is wide.
        self.footer = QWidget()
        self.footer.setObjectName("footerBar")
        self.footer.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.footer.setVisible(False)
        self.footer.setStyleSheet(f"""
            QWidget#footerBar {{
                background-color: {MD3_COLORS['bg_tertiary']};
                border: none;
                border-top: 1px solid {MD3_COLORS['surface_variant']};
            }}
        """)
        self._footer_flow = FlowLayout(self.footer, margin=12, hspacing=8, vspacing=8, right_count=2)
        self.footer.setMinimumHeight(56)
        
        # Quick select buttons (Material 3 Outlined Button)
        outlined_button_style = f"""
            QPushButton {{
                background-color: transparent;
                color: {MD3_COLORS['primary']};
                font-size: 13px;
                font-weight: 500;
                font-family: 'Roboto', 'Segoe UI', sans-serif;
                padding: 0px 12px;
                border: 1px solid {MD3_COLORS['outline']};
                border-radius: 20px;
                text-align: center;
            }}
            QPushButton:hover {{
                background-color: rgba(103, 80, 164, 0.08);
                border-color: {MD3_COLORS['primary']};
            }}
            QPushButton:pressed {{
                background-color: rgba(103, 80, 164, 0.12);
            }}
            QPushButton:focus {{
                border: 2px solid {MD3_COLORS['primary']};
            }}
            QPushButton:disabled {{
                color: #79747E;
                border-color: {MD3_COLORS['surface_variant']};
            }}
            QPushButton[quickSelected="true"] {{
                background-color: {MD3_COLORS['primary_container']};
                color: {MD3_COLORS['on_primary_container']};
                border-color: {MD3_COLORS['primary']};
            }}
            QPushButton[quickSelected="true"]:hover {{
                background-color: {MD3_COLORS['primary_container']};
                color: {MD3_COLORS['on_primary_container']};
            }}
        """
        
        def add_keep_button(text: str, tip: str, mode: str) -> QPushButton:
            button = QPushButton(text)
            button.setFixedHeight(40)
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            button.setToolTip(tip)
            button.setStyleSheet(outlined_button_style)
            text_width = button.fontMetrics().horizontalAdvance(text) + 28
            button.setFixedWidth(max(72, text_width))
            button.clicked.connect(lambda _checked=False, selected=mode: self._quick_select(selected))
            self._footer_flow.addWidget(button)
            return button

        keep_label = QLabel("Keep")
        keep_label.setFixedHeight(40)
        keep_label.setFixedWidth(keep_label.fontMetrics().horizontalAdvance("Keep") + 12)
        keep_label.setStyleSheet(f"color: {MD3_COLORS['on_surface_variant']}; font-size: 13px;")
        self._footer_flow.addWidget(keep_label)
        self.keep_newest_btn = add_keep_button(
            "Newest",
            "Keep the latest file. Same date and size still keeps one copy and marks the rest",
            "newest",
        )
        self.keep_oldest_btn = add_keep_button(
            "Oldest",
            "Keep the earliest file. Same date and size still keeps one copy and marks the rest",
            "oldest",
        )
        self.keep_smallest_btn = add_keep_button(
            "Smallest",
            "Keep the smallest file. Same size still keeps one copy and marks the rest",
            "keep_smallest",
        )
        self.keep_best_btn = add_keep_button(
            "Best",
            "Keep the highest resolution. Same size and date still keeps one copy and marks the rest",
            "best_res",
        )
        self.keep_raw_btn = add_keep_button(
            "RAW",
            "Prefer the RAW file when a group also contains a JPEG",
            "keep_raw",
        )
        self.keep_buttons = {
            "newest": self.keep_newest_btn,
            "oldest": self.keep_oldest_btn,
            "keep_smallest": self.keep_smallest_btn,
            "best_res": self.keep_best_btn,
            "keep_raw": self.keep_raw_btn,
        }

        # Scope toggle (Switch)
        toggle_container = QWidget()
        toggle_hbox = QHBoxLayout(toggle_container)
        toggle_hbox.setContentsMargins(0, 0, 0, 0)
        toggle_hbox.setSpacing(8)
        toggle_hbox.setAlignment(Qt.AlignmentFlag.AlignVCenter)  # Vertical center alignment
        toggle_container.setStyleSheet("background-color: transparent;") # Ensure transparent background for container
        
        self.scope_label = QLabel("This page")
        self.scope_label.setFixedWidth(self.scope_label.fontMetrics().horizontalAdvance("All results") + 8)
        self.scope_label.setStyleSheet(f"color: {MD3_COLORS['on_surface']}; font-size: 13px; font-family: 'Roboto', 'Segoe UI', sans-serif;")
        self.scope_label.setAlignment(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft)
        
        self.scope_toggle = ToggleSwitch(active_color=MD3_COLORS['primary'], bg_color=MD3_COLORS['surface_variant'])
        self.scope_toggle.setCursor(Qt.CursorShape.PointingHandCursor)
        self.scope_toggle.setToolTip("Apply Keep actions to this page, or to every page")
        self.scope_toggle.toggled.connect(self._update_scope_label)
        
        toggle_hbox.addWidget(self.scope_label, alignment=Qt.AlignmentFlag.AlignVCenter)
        toggle_hbox.addWidget(self.scope_toggle, alignment=Qt.AlignmentFlag.AlignVCenter)
        toggle_container.setFixedHeight(40)
        self._footer_flow.addWidget(toggle_container)

        self.skip_page_btn = QPushButton("Skip page")
        self.skip_page_btn.setToolTip(
            "Mark the groups on this page as Not duplicates and show the next ones.\n"
            "Groups with files marked for deletion stay."
        )
        self.skip_page_btn.clicked.connect(self._skip_page)
        self.undo_hide_btn = QPushButton("Undo hide")
        self.undo_hide_btn.setToolTip("Bring back what was hidden last (Ctrl+Z)")
        self.undo_hide_btn.clicked.connect(self._undo_last_hidden_group)
        for button in (self.skip_page_btn, self.undo_hide_btn):
            button.setFixedHeight(40)
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            button.setStyleSheet(outlined_button_style)
            self._fit_footer_button(button, button.text())
            self._footer_flow.addWidget(button)
        self.undo_hide_btn.setVisible(False)
        
        # Sort (No Label) - Custom QComboBox with centered text
        # Note: CenteredComboBox is already defined at the start of _setup_ui
        class PageComboBox(CenteredComboBox):
            """ComboBox for page selection that displays 'current/total' in the button but only page numbers in dropdown."""
            def __init__(self, parent=None):
                super().__init__(parent)
                self._total_pages = 1
            
            def set_total_pages(self, total: int):
                """Set the total number of pages for display."""
                self._total_pages = total
                self.update()  # Trigger repaint
            
            def paintEvent(self, event):
                # First, let the style draw the background and border
                opt = QStyleOptionComboBox()
                self.initStyleOption(opt)
                painter = QPainter(self)
                painter.setRenderHint(QPainter.RenderHint.Antialiasing)
                
                # Draw the combo box frame (background and border)
                self.style().drawComplexControl(QStyle.ComplexControl.CC_ComboBox, opt, painter, self)
                
                # Now draw centered text over the background
                text_rect = self.rect()
                # Account for padding (16px on each side)
                text_rect.adjust(16, 0, -16, 0)
                
                painter.setPen(QColor(MD3_COLORS['on_surface']))
                # Match exact font settings: 14px, weight 500 (Medium)
                font = self.font()
                font.setFamilies(["Roboto", "Segoe UI", "sans-serif"])
                font.setPixelSize(14)  # Match page_combo font size
                font.setWeight(QFont.Weight.Medium)  # 500
                painter.setFont(font)
                
                # Display "current/total" format in the button
                current_page = self.currentIndex() + 1 if self.currentIndex() >= 0 else 1
                display_text = f"{current_page}/{self._total_pages}"
                painter.drawText(text_rect, Qt.AlignmentFlag.AlignCenter | Qt.AlignmentFlag.AlignVCenter, display_text)
        
        self.sort_combo = CenteredComboBox()
        self.sort_combo.setFixedHeight(40)
        self.sort_combo.setStyleSheet(f"""
            QComboBox {{
                background-color: transparent;
                color: {MD3_COLORS['on_surface']};
                font-size: 13px;
                font-weight: 500;
                font-family: 'Roboto', 'Segoe UI', sans-serif;
                padding: 0px 16px;
                border: 1px solid {MD3_COLORS['outline']};
                border-radius: 20px;
            }}
            QComboBox::drop-down {{
                border: none;
                width: 0px;
                background-color: transparent;
                subcontrol-origin: padding;
                subcontrol-position: top right;
                padding: 0px;
                margin: 0px;
            }}
            QComboBox:hover {{
                border-color: {MD3_COLORS['on_surface']};
            }}
            QComboBox::down-arrow {{
                image: none;
                width: 0px;
                height: 0px;
                border: none;
            }}
            QComboBox QAbstractItemView {{
                background-color: {MD3_COLORS['surface']};
                border: 1px solid {MD3_COLORS['outline']};
                border-radius: 8px;
                selection-background-color: {MD3_COLORS['primary_container']};
                selection-color: {MD3_COLORS['on_primary_container']};
                outline: none;
                padding: 4px;
            }}
            QComboBox QAbstractItemView::item {{
                padding: 8px 16px;
                border-radius: 4px;
                min-height: 20px;
                text-align: center;
                font-size: 13px;
                font-weight: 500;
                font-family: 'Roboto', 'Segoe UI', sans-serif;
            }}
            QComboBox QAbstractItemView::item:hover {{
                background-color: {MD3_COLORS['surface_variant']};
            }}
            QComboBox QAbstractItemView::item:selected {{
                background-color: {MD3_COLORS['primary_container']};
                color: {MD3_COLORS['on_primary_container']};
            }}
        """)
        sort_items = [
            "Count (High-Low)", "Count (Low-High)", 
            "File Size (Large-Small)", "File Size (Small-Large)",
            "Name (A-Z)", "Name (Z-A)", "Newest First", "Oldest First"
        ]
        self.sort_combo.addItems(sort_items)
        self.sort_combo.setItemDelegate(CenteredComboDelegate(self.sort_combo))
        self.sort_combo.setToolTip("Sort duplicate groups")
        self.sort_combo.setCursor(Qt.CursorShape.PointingHandCursor)
        self.sort_combo.currentTextChanged.connect(self._on_sort_text_changed)
        self._fit_sort_combo()
        self._footer_flow.addWidget(self.sort_combo)
        
        # Paging (Material 3 Icon Buttons)
        icon_button_style = f"""
            QPushButton {{
                background-color: transparent;
                color: {MD3_COLORS['primary']};
                font-size: 24px;
                font-weight: 500;
                border: none;
                border-radius: 20px;
                min-width: 40px;
                min-height: 40px;
            }}
            QPushButton:hover {{
                background-color: {MD3_COLORS['primary_container']};
            }}
            QPushButton:pressed {{
                background-color: {MD3_COLORS['primary_container']};
                opacity: 0.8;
            }}
            QPushButton:disabled {{
                color: {MD3_COLORS['on_surface_variant']};
                opacity: 0.38;
            }}
        """
        
        self.prev_btn = QPushButton("◀")
        self.prev_btn.setFixedSize(40, 40)
        self.prev_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.prev_btn.setToolTip("Previous page (Alt+Left)")
        self.prev_btn.setStyleSheet(icon_button_style)
        self.prev_btn.clicked.connect(self._prev_page)
        
        # Page selector combo box (clickable page indicator)
        self.page_combo = PageComboBox()
        self.page_combo.setFixedSize(90, 40)
        self.page_combo.setStyleSheet(f"""
            QComboBox {{
                background-color: transparent;
                color: {MD3_COLORS['on_surface']};
                font-size: 14px;
                font-weight: 500;
                font-family: 'Roboto', 'Segoe UI', sans-serif;
                padding: 0px 8px;
                border: 1px solid {MD3_COLORS['outline']};
                border-radius: 20px;
            }}
            QComboBox::drop-down {{
                border: none;
                width: 24px;
                background-color: transparent;
                subcontrol-origin: padding;
                subcontrol-position: top right;
                padding: 0px 4px;
            }}
            QComboBox:hover {{
                border-color: {MD3_COLORS['on_surface']};
                background-color: {MD3_COLORS['surface_variant']};
            }}
            QComboBox::down-arrow {{
                image: none;
                width: 0px;
                height: 0px;
            }}
            QComboBox QAbstractItemView {{
                background-color: {MD3_COLORS['surface']};
                border: 1px solid {MD3_COLORS['outline']};
                border-radius: 8px;
                selection-background-color: {MD3_COLORS['primary_container']};
                selection-color: {MD3_COLORS['on_primary_container']};
                outline: none;
                padding: 4px;
            }}
            QComboBox QAbstractItemView::item {{
                padding: 8px 16px;
                border-radius: 4px;
                min-height: 20px;
                text-align: center;
                font-size: 14px;
                font-weight: 500;
                font-family: 'Roboto', 'Segoe UI', sans-serif;
            }}
            QComboBox QAbstractItemView::item:hover {{
                background-color: {MD3_COLORS['surface_variant']};
            }}
            QComboBox QAbstractItemView::item:selected {{
                background-color: {MD3_COLORS['primary_container']};
                color: {MD3_COLORS['on_primary_container']};
            }}
        """)
        self.page_combo.setItemDelegate(CenteredComboDelegate(self.page_combo))
        self.page_combo.currentIndexChanged.connect(self._on_page_selected)
        
        self.next_btn = QPushButton("▶")
        self.next_btn.setFixedSize(40, 40)
        self.next_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.next_btn.setToolTip("Next page (Alt+Right)")
        self.next_btn.setStyleSheet(icon_button_style)
        self.next_btn.clicked.connect(self._next_page)
        pager = QWidget()
        pager_layout = QHBoxLayout(pager)
        pager_layout.setContentsMargins(0, 0, 0, 0)
        pager_layout.setSpacing(4)
        pager_layout.addWidget(self.prev_btn)
        pager_layout.addWidget(self.page_combo)
        pager_layout.addWidget(self.next_btn)
        pager.setFixedHeight(40)
        self._footer_flow.addWidget(pager)

        self.page_size_combo = CenteredComboBox()
        self.page_size_combo.addItems([f"{count} / page" for count in PAGE_SIZE_OPTIONS])
        self.page_size_combo.setFixedHeight(40)
        self.page_size_combo.setCursor(Qt.CursorShape.PointingHandCursor)
        self.page_size_combo.setToolTip("Choose how many duplicate groups appear on each page")
        self.page_size_combo.setStyleSheet(self.page_combo.styleSheet())
        self.page_size_combo.setItemDelegate(CenteredComboDelegate(self.page_size_combo))
        self._sync_page_size_combo()
        self.page_size_combo.currentIndexChanged.connect(self._on_page_size_changed)
        self._fit_page_size_combo()
        self._footer_flow.addWidget(self.page_size_combo)
        
        # Delete button (Material 3 Error Button)
        self.delete_btn = QPushButton("Delete selected")
        self.delete_btn.setFixedHeight(40)
        self.delete_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.delete_btn.setToolTip("Move the marked copies to the Recycle Bin. One file in each group should stay.")
        self.delete_btn.setStyleSheet(f"""
            QPushButton {{
                background-color: {MD3_COLORS['error']};
                color: {MD3_COLORS['on_error']};
                font-size: 14px;
                font-weight: 600;
                font-family: 'Roboto', 'Segoe UI', sans-serif;
                padding: 0px 18px;
                border: none;
                border-radius: 20px;
                text-align: center;
            }}
            QPushButton:hover {{
                background-color: {MD3_COLORS['error']};
                opacity: 0.92;
            }}
            QPushButton:pressed {{
                background-color: {MD3_COLORS['error']};
                opacity: 0.8;
            }}
            QPushButton:disabled {{
                background-color: {MD3_COLORS['surface_variant']};
                color: {MD3_COLORS['on_surface_variant']};
                opacity: 0.38;
            }}
        """)
        self.delete_btn.setEnabled(False)
        self.delete_btn.clicked.connect(self._delete_selected)
        self._fit_footer_button(self.delete_btn, "Delete selected", pad=40, floor=120)
        self._footer_flow.addWidget(self.delete_btn)
        
        # Clear Selection button (Material 3 Text/Outlined Button)
        self.clear_select_btn = QPushButton("Clear")
        self.clear_select_btn.setFixedHeight(40)
        self.clear_select_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.clear_select_btn.setToolTip("Unmark every file currently marked for deletion")
        self.clear_select_btn.setStyleSheet(outlined_button_style)
        self.clear_select_btn.setEnabled(False)
        self._fit_footer_button(self.clear_select_btn, "Clear")
        self.clear_select_btn.clicked.connect(self._clear_selection)
        self._footer_flow.addWidget(self.clear_select_btn)
        
        self.main_layout.addWidget(self.footer)

        self.toast = Toast(central, MD3_COLORS)
        self.toast.action_clicked.connect(self._undo_last_hidden_group)
        for keys, handler in (
            ("Ctrl+Z", self._undo_last_hidden_group),
            ("Alt+Left", self._prev_page),
            ("Alt+Right", self._next_page),
        ):
            QShortcut(QKeySequence(keys), self).activated.connect(handler)

    def _show_toast(self, text: str, undo: bool = False):
        self._place_toast()
        self.toast.show_message(text, "Undo" if undo else "")

    def _place_toast(self):
        """Keep the message above the footer, which grows when its buttons wrap."""
        self.toast.bottom_margin = 20 + (self.footer.height() if self.footer.isVisible() else 0)
        self.toast.reposition()
    
    def _detach_widget(self, widget):
        """Remove a shared control from whichever layout currently holds it."""
        for layout in (
            self.path_hbox,
            self.control_layout,
            self.welcome_folder_layout,
            self.welcome_mode_layout,
            self.welcome_action_layout,
        ):
            layout.removeWidget(widget)
        widget.setParent(None)

    def _on_hash_mode_changed(self, index: int):
        """Keep the mode tooltip and the start-screen description in sync."""
        if 0 <= index < len(self._hash_mode_tips):
            self.hash_mode_combo.setToolTip(self._hash_mode_tips[index])
        if hasattr(self, "mode_hint") and 0 <= index < len(self._hash_mode_details):
            self.mode_hint.setText(self._hash_mode_details[index])
            self._fit_setup_card()

    def _sync_folder_hint(self):
        """Show the empty-folder prompt only on the start screen."""
        if not hasattr(self, "folder_empty_hint"):
            return
        show = (not self._controls_compact) and self.path_list_widget.count() == 0
        self.folder_empty_hint.setVisible(show)

    def _set_scan_controls_compact(self, compact: bool):
        """Park folder and mode controls in the top bar, or on the start card."""
        if self._controls_compact is compact:
            return
        self._controls_compact = compact
        for widget in (
            self.path_label,
            self.path_list_widget,
            self.add_btn,
            self.hash_mode_combo,
            self.scan_btn,
        ):
            self._detach_widget(widget)

        if compact:
            self.path_label.setVisible(True)
            self.path_hbox.addWidget(self.path_label)
            self.path_hbox.addWidget(self.path_list_widget, 1)
            self.path_hbox.addWidget(self.add_btn)
            self.control_layout.addWidget(self.hash_mode_combo)
            self.control_layout.addWidget(self.scan_btn)
            self.scan_btn.setFixedHeight(36)
            self.add_btn.setFixedHeight(36)
            self._fit_add_folder_button()
            self.hash_mode_combo.setFixedHeight(36)
            self.control_panel.setVisible(True)
            self.setup_card.setVisible(False)
            self.folder_empty_hint.setVisible(False)
            self.setup_card.setMinimumHeight(0)
            self.center_progress_container.setMinimumHeight(0)
        else:
            self.path_label.setVisible(False)
            self.welcome_folder_layout.addWidget(self.path_list_widget)
            self.welcome_folder_layout.addWidget(self.add_btn, 0, Qt.AlignmentFlag.AlignLeft)
            self.welcome_mode_layout.insertWidget(0, self.hash_mode_combo)
            self.welcome_action_layout.addWidget(self.scan_btn, 0, Qt.AlignmentFlag.AlignLeft)
            self.scan_btn.setFixedHeight(44)
            self.add_btn.setFixedHeight(40)
            self._fit_add_folder_button()
            self.hash_mode_combo.setFixedHeight(40)
            self.control_panel.setVisible(False)
            self.setup_card.setVisible(True)
            self.center_progress_container.setVisible(True)
            self.center_status_label.setVisible(False)
            self.center_progress_bar.setVisible(False)
        self._fit_to_width()
        self._adjust_path_list_height()
        self._refresh_hidden_actions()
        if self._scan_active:
            self._set_scan_inputs_enabled(False)
        self._fit_setup_card()

    def _show_setup(self, notice: str = ""):
        """Return to the centered folder and mode chooser."""
        self.setup_notice.setText(notice)
        self.setup_notice.setVisible(bool(notice))
        self._set_scan_controls_compact(False)
        self.center_status_label.clear()
        self.center_status_label.setVisible(False)
        self.center_progress_bar.setVisible(False)
        self.center_progress_container.setVisible(True)
        if hasattr(self, "groups_container"):
            self._clear_group_slots()
            self.groups_container.setVisible(False)
        self.status_label.setVisible(False)
        self.status_bar.setVisible(False)
        self._refresh_hidden_actions()
        self._fit_setup_card()

    def _fit_setup_card(self):
        """Keep the start card tall enough that its rows do not overlap."""
        if not hasattr(self, "setup_card") or getattr(self, "_fitting_setup", False):
            return
        self._fitting_setup = True
        try:
            self._fit_setup_card_now()
        finally:
            self._fitting_setup = False

    def _fit_setup_card_now(self):
        if self._controls_compact:
            self.setup_card.setMinimumHeight(0)
            self.center_progress_container.setMinimumHeight(0)
            return
        width = max(self.setup_card.width(), 520)
        for label in (self.setup_subtitle, self.folder_empty_hint, self.mode_hint, self.setup_notice):
            if not label.isVisible():
                label.setMinimumHeight(0)
                continue
            label.setMinimumHeight(label.heightForWidth(width - 56))
        self.setup_card.setMinimumHeight(0)
        self.setup_card.updateGeometry()
        if self.setup_card.layout() is not None:
            self.setup_card.layout().activate()
        height = self.setup_card.sizeHint().height()
        self.setup_card.setMinimumHeight(height)
        self.center_progress_container.setMinimumHeight(height + 48)

    def _adjust_path_list_height(self):
        """Give the folder list room on the start card, and keep the top bar short."""
        count = self.path_list_widget.count()
        for i in range(count):
            item = self.path_list_widget.item(i)
            if item:
                item.setSizeHint(QSize(-1, 36))
        if self._controls_compact:
            self.path_list_widget.setVisible(True)
            height = 36 if count <= 1 else 58
        elif count == 0:
            # An empty box on the start card sits on top of Add folder.
            self.path_list_widget.setVisible(False)
            height = 0
        else:
            self.path_list_widget.setVisible(True)
            visible_rows = min(count, 4)
            height = visible_rows * 40 + 8
        self.path_list_widget.setFixedHeight(height)
        self._sync_folder_hint()
        self.updateGeometry()
        self._fit_setup_card()

    def _path_list_key_press(self, event):
        """Handle Delete/Backspace key for folder removal."""
        if event.key() in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
            self._remove_selected_folder()
        else:
            # Fallback to standard QListWidget key handling
            QListWidget.keyPressEvent(self.path_list_widget, event)

    def _remove_folder_item(self, item: Optional[QListWidgetItem]):
        """Remove a folder row from the scan list."""
        if not item:
            return
        row = self.path_list_widget.row(item)
        if row >= 0:
            removed = self.path_list_widget.takeItem(row)
            if removed:
                del removed

    def _remove_selected_folder(self):
        """Remove the currently selected folder row."""
        self._remove_folder_item(self.path_list_widget.currentItem())

    def _show_path_context_menu(self, position):
        from PySide6.QtWidgets import QMenu  # type: ignore[reportMissingImports]
        menu = QMenu()
        remove_action = menu.addAction("Remove Folder")
        action = menu.exec(self.path_list_widget.mapToGlobal(position))
        if action == remove_action:
            self._remove_selected_folder()

    def _browse_path(self):
        # Get last path from settings to open dialog at that location
        last_path = self.settings.value("last_browse_path", "")
        if not last_path or not os.path.exists(last_path):
            last_path = os.path.expanduser("~")
        
        path = QFileDialog.getExistingDirectory(self, "Select Folder to Scan", last_path)
        if path:
            path = os.path.normpath(path)
            # Save the selected path for next time (but don't auto-add to list)
            self.settings.setValue("last_browse_path", path)
            # Add to list if not already there
            self._add_folder_to_list(path)
    
    def _add_folder_to_list(self, path: str):
        """Add a folder to the path list if not already present."""
        items = [self.path_list_widget.item(i).data(Qt.UserRole) for i in range(self.path_list_widget.count())]
        if os.path.normcase(path) not in [os.path.normcase(existing) for existing in items]:
            item = QListWidgetItem("") # Keep text empty to avoid duplication with custom widget
            item.setData(Qt.UserRole, path)
            item.setSizeHint(QSize(-1, 36))
            self.path_list_widget.addItem(item)

            row_widget = QFrame()
            row_widget.setStyleSheet("background-color: transparent; border: none;")
            row_layout = QHBoxLayout(row_widget)
            row_layout.setContentsMargins(8, 0, 4, 0)
            row_layout.setSpacing(6)

            label = ElidedLabel(path)
            label.setStyleSheet(f"color: {MD3_COLORS['on_surface']}; font-size: 12px; background-color: transparent; border: none;")
            label.setToolTip(path)
            row_layout.addWidget(label, stretch=1)

            remove_btn = QPushButton("×")
            remove_btn.setFixedSize(18, 18)
            remove_btn.setCursor(Qt.CursorShape.PointingHandCursor)
            remove_btn.setToolTip("Remove folder")
            remove_btn.setStyleSheet(f"""
                QPushButton {{
                    background-color: transparent;
                    color: {MD3_COLORS['on_surface_variant']};
                    border: none;
                    border-radius: 9px;
                    font-size: 14px;
                    font-weight: 600;
                    padding: 0px;
                }}
                QPushButton:hover {{
                    background-color: {MD3_COLORS['error_container']};
                    color: {MD3_COLORS['error']};
                }}
            """)
            remove_btn.clicked.connect(lambda _checked=False, item=item: self._remove_folder_item(item))
            row_layout.addWidget(remove_btn)

            self.path_list_widget.setItemWidget(item, row_widget)
    
    def _on_folders_dropped(self, paths: list):
        """Handle folders dropped on results area - supports multiple folders."""
        if self._scan_active:
            return
        for path in paths:
            self._add_folder_to_list(path)
    
    def _ensure_previous_scan_stopped(self) -> bool:
        """Make sure no previous scan thread is still running before starting a new one.

        A single ScanEngine instance is reused across scans; if an old scan thread is
        still alive when a new one starts, both would mutate the engine's shared state
        (scan_cancelled, file_groups_raw, caches) concurrently. Returns True once it's
        safe to proceed, False if the old thread refused to stop in time.
        """
        old_thread = getattr(self, '_scan_thread', None)
        if old_thread is None or not old_thread.is_alive():
            return True
        self.engine.scan_cancelled = True
        old_thread.join(timeout=10.0)
        if old_thread.is_alive():
            logger.debug("DEBUG: Previous scan thread did not stop within timeout")
            dialog = CustomDialog(
                self, title="Busy",
                message="The previous scan is still shutting down. Please try again in a moment.",
                buttons=["OK"]
            )
            dialog.exec()
            return False
        return True

    def _ensure_embedding_verification_ready(self) -> bool:
        """Make sure AI Embedding verification can actually run before starting a scan
        with it enabled: onnxruntime must be installed, and the small pretrained model
        must be downloaded (with the user's consent, since it needs one internet fetch).
        Returns True once ready, False if the user should not proceed.
        """
        from core.engine import (
            ONNXRUNTIME_AVAILABLE, is_embedding_model_downloaded, download_embedding_model,
            EMBEDDING_MODEL_URL, EMBEDDING_MODEL_APPROX_SIZE_MB, EMBEDDING_MODEL_FILENAME
        )

        if not ONNXRUNTIME_AVAILABLE:
            dialog = CustomDialog(
                self, title="Missing Dependency",
                message=(
                    "AI Embedding verification requires the <b>onnxruntime</b> package, "
                    "which isn't installed.<br><br>Install it with:<br><code>pip install onnxruntime</code>"
                ),
                buttons=["OK"]
            )
            dialog.exec()
            return False

        if is_embedding_model_downloaded():
            return True

        confirm = CustomDialog(
            self, title="Download AI Model",
            message=(
                f"AI verification needs a one-time download of the SSCD copy-detection "
                f"model (<b>{EMBEDDING_MODEL_FILENAME}</b>, ~{EMBEDDING_MODEL_APPROX_SIZE_MB}MB) from:"
                f"<br>{EMBEDDING_MODEL_URL}<br><br>"
                f"It will be cached locally afterward &mdash; no further downloads needed. Download now?"
            ),
            buttons=["Cancel", "Download"]
        )
        if confirm.exec() != "Download":
            return False

        progress_dialog = QDialog(self)
        progress_dialog.setWindowTitle("CloneWiper")
        progress_dialog.setModal(True)
        progress_dialog.setFixedSize(380, 120)
        layout = QVBoxLayout(progress_dialog)
        layout.setContentsMargins(20, 20, 20, 20)
        label = QLabel(f"Downloading AI model (~{EMBEDDING_MODEL_APPROX_SIZE_MB}MB)...")
        bar = QProgressBar()
        bar.setRange(0, 100)
        layout.addWidget(label)
        layout.addWidget(bar)

        class _DownloadSignals(QObject):
            progress = Signal(float)
            done = Signal(bool)

        signals = _DownloadSignals()
        signals.progress.connect(lambda p: bar.setValue(int(p * 100)))

        outcome = {'success': False}

        def _on_done(success: bool):
            outcome['success'] = success
            progress_dialog.accept()

        signals.done.connect(_on_done)

        def _worker():
            ok = download_embedding_model(progress_callback=signals.progress.emit)
            signals.done.emit(ok)

        threading.Thread(target=_worker, daemon=True).start()
        progress_dialog.exec()

        if not outcome['success']:
            dialog = CustomDialog(
                self, title="Download Failed",
                message="Could not download the AI model. Check your internet connection and try again.",
                buttons=["OK"]
            )
            dialog.exec()
            return False
        return True

    def _set_scan_inputs_enabled(self, enabled: bool):
        """Lock folder and mode controls while a scan is running."""
        if hasattr(self, "path_list_widget"):
            self.path_list_widget.setEnabled(enabled)
        if hasattr(self, "add_btn"):
            self.add_btn.setEnabled(enabled)
        if hasattr(self, "hash_mode_combo"):
            self.hash_mode_combo.setEnabled(enabled)

    def _bind_scan_button(self, handler):
        try:
            self.scan_btn.clicked.disconnect()
        except (RuntimeError, TypeError):
            pass
        self.scan_btn.clicked.connect(handler)

    def _begin_scan_session(self) -> int:
        self._scan_generation += 1
        self._sort_generation += 1
        self._quick_generation += 1
        self._quick_select_mode = None
        self._bg_handlers.clear()
        self.engine._file_stat_cache = {}
        self.engine._image_dimension_cache = {}
        self._scan_active = True
        self._set_scan_inputs_enabled(False)
        self.scan_btn.setText("Cancel")
        self.scan_btn.setEnabled(True)
        self._bind_scan_button(self._cancel_scanning)
        return self._scan_generation

    def _finish_scan_session(self):
        self._scan_active = False
        self._set_scan_inputs_enabled(True)
        self.scan_btn.setText("Scan")
        self.scan_btn.setEnabled(True)
        self._bind_scan_button(self._start_scanning)

    def _is_current_scan(self, scan_id: int) -> bool:
        return self._scan_active and scan_id == self._scan_generation

    def _refresh_hidden_actions(self):
        hidden_now = bool(self._hidden_stack)
        remembered = bool(self._reviewed_groups)
        if hasattr(self, "undo_hide_btn"):
            self.undo_hide_btn.setVisible(hidden_now)
            self._reflow_footer()
        if hasattr(self, "setup_undo_hide_btn"):
            compact = getattr(self, "_controls_compact", False)
            self.setup_undo_hide_btn.setVisible(hidden_now and not compact)
        if hasattr(self, "clear_hidden_btn"):
            count = len(self._reviewed_groups)
            compact = getattr(self, "_controls_compact", False)
            self.clear_hidden_btn.setVisible(remembered and not compact)
            if count:
                word = "group" if count == 1 else "groups"
                self.clear_hidden_btn.setText(f"Show {count} hidden {word} next scan")

    def _clear_reviewed_history(self):
        self._reviewed_groups.clear()
        self._hidden_stack.clear()
        self._reviewed_skipped = 0
        self._save_reviewed()
        self._refresh_hidden_actions()
        if hasattr(self, "setup_notice"):
            self.setup_notice.setText("Hidden groups will show again on the next scan.")
            self.setup_notice.setVisible(True)

    def _open_path(self, path: str):
        if path and os.path.exists(path):
            QDesktopServices.openUrl(QUrl.fromLocalFile(path))

    def _reveal_path(self, path: str):
        if not path or not os.path.exists(path):
            return
        if sys.platform.startswith("win"):
            import subprocess
            subprocess.Popen(["explorer", "/select,", os.path.normpath(path)])
            return
        folder = path if os.path.isdir(path) else os.path.dirname(path)
        QDesktopServices.openUrl(QUrl.fromLocalFile(folder))

    def _start_scanning(self):
        if not self._ensure_previous_scan_stopped():
            return
        paths = [self.path_list_widget.item(i).data(Qt.UserRole) for i in range(self.path_list_widget.count())]
        if not paths:
            dialog = CustomDialog(self, title="Warning", message="Please select at least one folder to scan.", buttons=["OK"])
            dialog.exec()
            return
        
        valid_paths = [p for p in paths if os.path.exists(p)]
        
        if not valid_paths:
            dialog = CustomDialog(self, title="Error", message="No valid paths found!", buttons=["OK"])
            dialog.exec()
            return
        
        self.scan_paths = valid_paths

        # Get hash mode: 0=MD5, 1=Single Perceptual, 2=Multi-Algorithm, 3=Single+ORB,
        # 4=Multi+ORB, 5=Multi+AI Embedding
        hash_mode = self.hash_mode_combo.currentIndex()
        use_imagehash = 0 < hash_mode < 6  # True for perceptual hash modes
        use_multi_hash = hash_mode in (2, 4, 5)  # True for multi-algorithm modes
        use_orb_verification = hash_mode == 3 or hash_mode == 4  # True for ORB modes
        use_embedding_verification = hash_mode == 5  # True for AI embedding mode

        if use_embedding_verification and not self._ensure_embedding_verification_ready():
            return

        self.setup_notice.clear()
        self.setup_notice.setVisible(False)
        self._set_scan_controls_compact(True)
        scan_id = self._begin_scan_session()
        self.engine.status_callback = lambda message, sid=scan_id: self.status_updated.emit(sid, str(message))
        self.engine.progress_callback = lambda value, sid=scan_id: self.progress_updated.emit(sid, value)
        self.engine.results_callback = lambda groups, sid=scan_id: self.results_ready.emit(sid, groups)

        # Center progress container will be shown via status callback
        # Don't update status_label during scanning to avoid duplication with center display

        # Clear previous results
        self.file_groups = {}
        self.file_groups_raw = {}
        # Clear selection state when starting new scan
        self.selection_state.clear()
        # Reset delete button counter
        self._update_delete_ui()
        # Reset page navigation
        self.current_page = 0
        self.page_combo.blockSignals(True)
        self.page_combo.set_total_pages(1)  # Set total pages for display
        self.page_combo.clear()
        self.page_combo.addItem("1")
        self.page_combo.setCurrentIndex(0)
        self.page_combo.blockSignals(False)
        self.prev_btn.setEnabled(False)
        self.next_btn.setEnabled(False)
        self._highlight_quick_select_mode(None)
        self._hidden_stack.clear()
        self._refresh_hidden_actions()
        
        # Reset status label to initial instruction when clearing results
        self.status_label.setText("")
        self.status_bar.setVisible(False)
        self._clear_group_slots()
        if hasattr(self, "groups_container"):
            self.groups_container.setVisible(False)
        
        # Show center progress container with progress bar and hide upper left status label
        self.center_progress_container.setVisible(True)
        self.center_status_label.setVisible(True)
        self.center_status_label.setText("Initializing scan...")
        self.center_progress_bar.setVisible(True)  # Show progress bar during scanning
        self.center_progress_bar.set_fraction(0)
        self._scan_status_message = "Initializing scan..."
        self.status_label.setVisible(False)
        self.status_bar.setVisible(False)
        
        # Hide footer during scanning
        if hasattr(self, 'footer'):
            self.footer.setVisible(False)
        
        # Store scan thread reference for potential cancellation
        self._scan_thread = None
        
        # Run scan in background thread
        def scan_thread():
            try:
                logger.debug(f"DEBUG: Starting scan thread for paths: {valid_paths}")
                logger.debug(f"DEBUG: use_imagehash={use_imagehash}")
                # Ensure callbacks are set
                logger.debug(f"DEBUG: status_callback={self.engine.status_callback}")
                logger.debug(f"DEBUG: progress_callback={self.engine.progress_callback}")
                logger.debug(f"DEBUG: results_callback={self.engine.results_callback}")
                
                # Test callback immediately
                self.engine.status_callback("Scan thread started...")
                self.engine.progress_callback(0.01)
                
                self.engine.scan_duplicate_files(valid_paths, use_imagehash, use_multi_hash, use_orb_verification, use_embedding_verification)
                logger.debug("DEBUG: Scan completed")
            except Exception as e:
                logger.debug("Scan thread exception: %s", e, exc_info=True)
                # Report error via status callback
                self.engine.status_callback(f"Scan error: {e}")
                self.engine.results_callback({})
        
        self._scan_thread = threading.Thread(target=scan_thread, daemon=True)
        self._scan_thread.start()
        logger.debug(f"DEBUG: Scan thread started, thread={self._scan_thread}")
    
    def _on_progress(self, value: float):
        """Progress callback from engine (thread-safe via Signal)."""
        self.progress_updated.emit(self._scan_generation, value)
    
    def _on_status(self, message: str):
        """Status callback from engine (thread-safe via Signal)."""
        self.status_updated.emit(self._scan_generation, str(message))
    
    def _on_results(self, duplicate_groups: Dict[str, List[str]]):
        """Results callback from engine (thread-safe via Signal)."""
        self.results_ready.emit(self._scan_generation, duplicate_groups)
    
    @Slot(int, float)
    def _on_progress_slot(self, scan_id: int, value: float):
        """Slot for progress updates (runs on main thread)."""
        if self._is_current_scan(scan_id):
            self.center_progress_bar.set_fraction(value)
            self._refresh_center_scan_display()

    def _refresh_center_scan_display(self) -> None:
        """Keep status text and progress bar in sync during scans."""
        if not self._scan_active:
            return
        pct = self.center_progress_bar.percent()
        message = getattr(self, "_scan_status_message", "")
        if pct > 0 and message:
            self.center_status_label.setText(f"{message} ({pct}%)")
        elif message:
            self.center_status_label.setText(message)
    
    @Slot(int, str)
    def _on_status_slot(self, scan_id: int, message: str):
        """Slot for status updates (runs on main thread)."""
        if self._is_current_scan(scan_id):
            # The engine reports "3/4 Scanning: detail"
            step = re.match(r"(\d+)/(\d+) Scanning: (.*)", message, re.S)
            if step:
                message = f"Step {step[1]} of {step[2]}  ·  {step[3]}"
            self._scan_status_message = message
            self.center_progress_container.setVisible(True)
            self.center_progress_bar.setVisible(True)
            self.status_label.setVisible(False)
            self.status_bar.setVisible(False)
            self._refresh_center_scan_display()
        elif self._controls_compact and not self._scan_active:
            self.status_label.setText(message)
            self.status_label.setVisible(bool(message))
            self.status_bar.setVisible(bool(message))
            self.center_progress_container.setVisible(False)
            self.center_progress_bar.setVisible(False)
    
    @Slot(int, dict)
    def _on_results_slot(self, scan_id: int, duplicate_groups: Dict[str, List[str]]):
        """Slot for results updates (runs on main thread)."""
        if scan_id != self._scan_generation or not self._scan_active:
            return
        threading.Thread(target=self._cleanup_thumbnail_cache, daemon=True).start()
        self._display_results(duplicate_groups)

    def _discard_leftover_thumbnails(self):
        """Drop thumbnails left on disk by a session that did not close cleanly."""
        try:
            self.persistent_cache.erase()
        except Exception as e:
            logger.debug("Thumbnail cache erase failed: %s", e)

    def clear_thumbnail_cache(self):
        """Delete the thumbnail database when the window is closing."""
        if getattr(self, "_thumbnail_cache_cleared", False):
            return
        self._thumbnail_cache_cleared = True
        try:
            self.thread_pool.clear()
            self.thread_pool.waitForDone(2000)
        except Exception as e:
            logger.debug("Thumbnail workers did not stop: %s", e)
        try:
            self.persistent_cache.clear()
        except Exception as e:
            logger.debug("Thumbnail cache clear failed: %s", e)

    def _cleanup_thumbnail_cache(self, vacuum: bool = False):
        """Keep persistent cache focused on recent expensive media thumbnails."""
        try:
            self.persistent_cache.restrict_to_extensions(ThumbnailWorker.PERSISTENT_CACHE_EXTS)
            self.persistent_cache.cleanup(max_days=30, vacuum=vacuum)
        except Exception as e:
            logger.debug("Thumbnail cache cleanup failed: %s", e)
    
    
    def _cancel_scanning(self):
        """Cancel the current scanning process."""
        logger.debug("DEBUG: Cancel scanning requested")
        # Set cancellation flag in engine
        self.engine.scan_cancelled = True
        self._scan_generation += 1
        self._finish_scan_session()
        self._show_setup()
        
        # Hide footer on cancel
        if hasattr(self, 'footer'):
            self.footer.setVisible(False)

        # Note: intentionally not clearing self._scan_thread here. The thread is only
        # cooperatively cancelled (checks scan_cancelled periodically) and may still be
        # running; _ensure_previous_scan_stopped() needs this reference to join it before
        # a new scan starts.

    def _display_results(self, duplicate_groups: Dict[str, List[str]]):
        """Display scan results."""
        logger.debug(f"DEBUG: _display_results called with {len(duplicate_groups)} groups")
        
        # Hide center progress container and show results
        self.center_progress_container.setVisible(False)
        self.center_progress_bar.setVisible(False)  # Hide progress bar
        
        self._finish_scan_session()
        
        # Copy rather than alias: this dict is also held by the engine as its own
        # file_groups_raw, so keeping the same object risks the UI iterating it while
        # a stray scan thread mutates it. Groups already marked as not duplicates
        # are left out, so a later scan of the same files does not show them again.
        visible_groups, skipped = filter_reviewed_groups(duplicate_groups, self._reviewed_groups)
        self._reviewed_skipped = skipped
        self.file_groups_raw = dict(visible_groups)
        self.center_progress_bar.set_fraction(0)

        if not visible_groups:
            self.file_groups = {}
            self.center_progress_container.setVisible(False)
            self.center_progress_bar.setVisible(False)
            self._show_empty_results()
            return

        current_sort = self.sort_combo.currentText()
        snapshot = {key: list(files) for key, files in visible_groups.items()}
        logger.debug(f"DEBUG: Applying current sorting: {current_sort}")
        self._sort_and_show(snapshot, current_sort, reset_page=True)

    def _result_file_count(self, groups: Dict[str, List[str]]) -> int:
        return sum(len(files) for files in groups.values())

    def _run_background(self, work: Callable[[], object], finish: Callable[[object], None]) -> None:
        """Run disk or decode work off the UI thread, then finish on the UI thread."""
        self._bg_seq += 1
        seq = self._bg_seq

        def handler(payload: object) -> None:
            finish(payload)

        self._bg_handlers[seq] = handler

        def run() -> None:
            try:
                payload = ("ok", work())
            except Exception as exc:
                logger.warning("Background task failed: %s", exc, exc_info=True)
                payload = ("error", None)
            self._background_finished.emit(seq, payload)

        threading.Thread(target=run, name="clonewiper-bg", daemon=True).start()

    @Slot(int, object)
    def _on_background_finished(self, seq: int, payload: object) -> None:
        handler = self._bg_handlers.pop(seq, None)
        if handler is not None:
            handler(payload)

    def _show_empty_results(self) -> None:
        """Scan finished with nothing left to review."""
        self._results_summary = ""
        skipped = getattr(self, "_reviewed_skipped", 0) or 0
        if skipped:
            word = "group" if skipped == 1 else "groups"
            notice = (
                f"Hidden {skipped} reviewed {word}. Those files stay on disk, "
                "and the same sets stay hidden on later scans."
            )
        else:
            notice = (
                "No duplicates in these folders. Try another folder, "
                "or a broader photo mode if you expected similar images."
            )
        self._show_setup(notice)
        if hasattr(self, "footer"):
            self.footer.setVisible(False)
        self._refresh_hidden_actions()

    def _show_sorted_results(self, *, reset_page: bool) -> None:
        """Show the current file_groups after sorting."""
        if not self.file_groups:
            self.center_progress_container.setVisible(False)
            self.center_progress_bar.setVisible(False)
            self._show_empty_results()
            return
        self.center_progress_container.setVisible(False)
        self.center_progress_bar.setVisible(False)
        self._results_summary = self._compose_results_summary(self.file_groups)
        self.status_label.setText(self._results_summary)
        self.status_label.setVisible(True)
        self.status_bar.setVisible(True)
        if hasattr(self, "footer"):
            self.footer.setVisible(True)
        self._update_image_button_visibility()
        try:
            if reset_page:
                self._render_page(0)
            else:
                self._refresh_display()
        except Exception as e:
            logger.debug("Error in _render_page: %s", e, exc_info=True)

    def _sort_and_show(self, groups: Dict[str, List[str]], sort_value: str, *, reset_page: bool) -> None:
        """Sort duplicate groups. Large cold caches leave the UI thread."""
        self._sort_generation += 1
        generation = self._sort_generation
        snapshot = {key: list(files) for key, files in groups.items()}
        file_count = self._result_file_count(snapshot)
        if file_count <= BACKGROUND_FILE_LIMIT or self.engine.stats_are_cached(snapshot):
            self.file_groups = self.engine.apply_sorting(snapshot, sort_value, group_by_type=False)
            self._show_sorted_results(reset_page=reset_page)
            return

        self.center_progress_container.setVisible(True)
        self.center_progress_bar.setVisible(False)
        if hasattr(self, "center_status_label"):
            self.center_status_label.setText("Sorting results…")
        self.status_label.setText("Sorting results…")
        self.status_label.setVisible(True)
        self.status_bar.setVisible(True)

        def work():
            return self.engine.apply_sorting(snapshot, sort_value, group_by_type=False)

        def finish(payload: object) -> None:
            if generation != self._sort_generation or self._scan_active:
                return
            status, value = payload
            self.file_groups = snapshot if status != "ok" else value
            self._show_sorted_results(reset_page=reset_page)

        self._run_background(work, finish)

    def _build_results_summary(self, groups: Dict[str, List[str]]) -> str:
        """One-line result summary: counts plus space recoverable by keeping one file."""
        file_count = 0
        reclaim = 0
        for files in groups.values():
            sizes = []
            for file_path in files:
                stat_record = self.engine.cached_file_stat(file_path)
                if stat_record is None:
                    continue
                sizes.append(stat_record[0])
            file_count += len(files)
            if len(sizes) > 1:
                reclaim += sum(sizes) - max(sizes)
        group_word = "group" if len(groups) == 1 else "groups"
        file_word = "file" if file_count == 1 else "files"
        summary = f"{len(groups)} {group_word}  ·  {file_count} {file_word}"
        if reclaim > 0:
            summary += f"  ·  {format_byte_size(reclaim)} reclaimable if you keep one file per group"
        return summary

    def _compose_results_summary(self, groups: Dict[str, List[str]]) -> str:
        """Result counts, plus how many reviewed groups were left out."""
        summary = self._build_results_summary(groups)
        skipped = getattr(self, "_reviewed_skipped", 0) or 0
        if skipped:
            word = "group" if skipped == 1 else "groups"
            summary += f"  ·  {skipped} reviewed {word} hidden"
        return summary

    def _files_for_group(self, group_id: str) -> List[str]:
        """Files currently shown for a group."""
        if self.file_groups and group_id in self.file_groups:
            return list(self.file_groups[group_id])
        if self.file_groups_raw and group_id in self.file_groups_raw:
            return list(self.file_groups_raw[group_id])
        widget = self._group_widgets.get(group_id)
        return list(widget.files) if widget else []

    def _keep_whole_group(self, group_id: str):
        """Mark every file in one group as Keep."""
        files = self._files_for_group(group_id)
        widget = self._group_widgets.get(group_id)
        for path in files:
            self.selection_state[path] = False
            if widget:
                widget.set_selection(path, False)
        self._update_delete_ui()

    def _delete_whole_group(self, group_id: str):
        """Mark every file in one group for deletion. The footer button removes them."""
        files = self._files_for_group(group_id)
        widget = self._group_widgets.get(group_id)
        for path in files:
            self.selection_state[path] = True
            if widget:
                widget.set_selection(path, True)
        self._update_delete_ui()

    def _save_reviewed(self):
        self._review_index = ReviewIndex(self._reviewed_groups)
        try:
            save_reviewed_groups(self._reviewed_groups)
        except OSError as error:
            logger.warning("Could not save reviewed groups: %s", error)
            self._show_toast("Could not save this choice. It will only last until you close the app.")

    def _mark_group_not_duplicates(self, group_id: str):
        """Hide a group the user has checked and wants to keep as-is."""
        if self._hide_groups([group_id]):
            self._show_toast("Hidden. These files will not be shown together again.", undo=True)

    def _skip_page(self):
        """Mark every undecided group on this page as reviewed, then show what follows."""
        undecided = [
            group_id for group_id, files in self._page_group_items
            if not any(self.selection_state.get(path) for path in files)
        ]
        if not undecided:
            self._show_toast("Every group here has files marked for deletion. Delete or clear them first.")
            return
        count = self._hide_groups(undecided)
        self.scroll_area.verticalScrollBar().setValue(0)
        word = "group" if count == 1 else "groups"
        self._show_toast(f"Skipped {count} {word}. They stay hidden on later scans.", undo=True)

    def _hide_groups(self, group_ids: List[str]) -> int:
        """Remember groups as not duplicates and take them out of the results."""
        keys = []
        for group_id in group_ids:
            files = self._files_for_group(group_id)
            if remember_group(self._reviewed_groups, files):
                keys.append(group_key(files))
        if not keys:
            return 0
        self._save_reviewed()
        # A decision can also settle smaller groups made of the same files.
        hidden = [
            (group_id, list(files)) for group_id, files in (self.file_groups or {}).items()
            if self._review_index.is_reviewed(files)
        ]
        self._hidden_stack.append({"groups": hidden, "keys": keys})
        for group_id, files in hidden:
            self.file_groups.pop(group_id, None)
            if self.file_groups_raw:
                self.file_groups_raw.pop(group_id, None)
            for path in files:
                self.selection_state.pop(path, None)
        self._reviewed_skipped = (self._reviewed_skipped or 0) + len(hidden)
        self._refresh_hidden_actions()
        self._update_delete_ui()
        if not self.file_groups:
            self._results_summary = ""
            self._show_setup("All groups reviewed. Hidden files stay on disk, and the same sets stay hidden on later scans.")
            self.footer.setVisible(False)
            return len(hidden)
        self._results_summary = self._compose_results_summary(self.file_groups)
        self._remove_from_page([group_id for group_id, _files in hidden])
        return len(hidden)

    def _undo_last_hidden_group(self):
        """Put back the groups from the last hide action."""
        if not self._hidden_stack or self._scan_active:
            return
        batch = self._hidden_stack.pop()
        for key in batch["keys"]:
            forget_group(self._reviewed_groups, key)
        self._save_reviewed()
        self.toast.dismiss()
        self._reviewed_skipped = max(0, (self._reviewed_skipped or 0) - len(batch["groups"]))
        restored = dict(self.file_groups_raw or {})
        restored.update({group_id: list(files) for group_id, files in batch["groups"]})
        self.file_groups_raw = restored
        self.file_groups = self.engine.apply_sorting(
            restored, self.sort_combo.currentText(), group_by_type=False
        )
        self._refresh_hidden_actions()
        self._set_scan_controls_compact(True)
        self.setup_card.setVisible(False)
        self.center_progress_container.setVisible(False)
        self.groups_container.setVisible(True)
        self.footer.setVisible(True)
        self._results_summary = self._compose_results_summary(self.file_groups)
        self.status_label.setVisible(True)
        self._update_image_button_visibility()
        self._refresh_display()

    def _remove_from_page(self, group_ids: List[str]):
        """Fold removed groups away and append the ones that move up.

        The other groups keep their widgets, thumbnails and scroll position.
        """
        total = len(self.file_groups)
        page = min(self.current_page, (total - 1) // self.groups_per_page)
        if page != self.current_page:
            self._render_page(page)
            return
        start = page * self.groups_per_page
        items = list(self.file_groups.items())[start:start + self.groups_per_page]
        gone = [self._group_widgets.pop(group_id, None) for group_id in group_ids]
        gone = [widget for widget in gone if widget is not None]
        if len(gone) > 10 or any(gid not in dict(items) for gid in self._group_widgets):
            self._render_page(page)
            return
        for widget in gone:
            def discard(widget=widget):
                self.groups_layout.removeWidget(widget)
                widget.hide()
                widget.deleteLater()
            widget.collapse_away(discard)
        self._page_group_items = items
        self._page_group_offset = start
        self._page_total_groups = total
        for index, (group_id, _files) in enumerate(items):
            widget = self._group_widgets.get(group_id)
            if widget is None:
                self.groups_layout.addWidget(self._build_group_widget(index))
            else:
                widget.set_position(start + index, total)
        self._apply_remembered_quick_select(items)
        self._update_pager()
        self._update_page_status()
    
    def _clear_group_slots(self):
        """Drop placeholders and live group rows for the current page."""
        self._group_widgets.clear()
        self._page_group_items = []
        self._page_group_offset = 0
        self._page_total_groups = 0
        self._thumb_in_flight.clear()
        self.thread_pool.clear()  # Previews still queued for the old page
        if hasattr(self, "_active_signals"):
            self._active_signals.clear()
        if not hasattr(self, "groups_layout"):
            return
        while self.groups_layout.count():
            item = self.groups_layout.takeAt(0)
            widget = item.widget() if item else None
            if widget:
                widget.deleteLater()

    def _make_group_placeholder(self) -> QWidget:
        slot = QWidget()
        slot.setFixedHeight(GROUP_SLOT_HEIGHT)
        slot.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        return slot

    def _replace_group_slot(self, index: int, widget: QWidget):
        if index < 0 or index >= self.groups_layout.count():
            return
        item = self.groups_layout.takeAt(index)
        old = item.widget() if item else None
        self.groups_layout.insertWidget(index, widget)
        if old is not None:
            old.deleteLater()

    def _visible_group_range(self) -> Tuple[int, int]:
        """Indexes of page groups that sit in or near the viewport."""
        count = len(self._page_group_items)
        if count == 0:
            return 0, -1
        spacing = self.groups_layout.spacing()
        slot_span = GROUP_SLOT_HEIGHT + spacing
        view_top = self.scroll_area.verticalScrollBar().value()
        view_bottom = view_top + self.scroll_area.viewport().height()
        container_y = self.groups_container.pos().y()
        first = max(0, (view_top - container_y) // slot_span - GROUP_VIEW_BUFFER)
        last = min(
            count - 1,
            (view_bottom - container_y) // slot_span + GROUP_VIEW_BUFFER,
        )
        return int(first), int(last)

    def _schedule_hydrate_visible_groups(self, *_args):
        if not self._page_group_items or self._hydrate_scheduled:
            return
        self._hydrate_scheduled = True
        QTimer.singleShot(0, self._hydrate_visible_groups)

    def _hydrate_visible_groups(self):
        """Show every group on the page so the wrapping comparison gallery can size itself."""
        self._hydrate_scheduled = False
        count = len(self._page_group_items)
        if count == 0 or not self.groups_container.isVisible():
            return
        for index in range(count):
            self._hydrate_group_slot(index)

    def _hydrate_group_slot(self, index: int):
        if self._page_group_items[index][0] not in self._group_widgets:
            self._replace_group_slot(index, self._build_group_widget(index))

    def _build_group_widget(self, index: int) -> GroupWidget:
        group_id, files = self._page_group_items[index]
        group_widget = GroupWidget(
            group_id,
            files,
            group_index=self._page_group_offset + index,
            total_groups=self._page_total_groups,
            new_files=self._review_index.new_files(files),
        )
        group_widget.selection_changed.connect(self._on_selection_changed)
        group_widget.not_duplicates.connect(self._mark_group_not_duplicates)
        group_widget.keep_group.connect(self._keep_whole_group)
        group_widget.delete_group.connect(self._delete_whole_group)
        group_widget.file_open.connect(self._open_path)
        group_widget.file_reveal.connect(self._reveal_path)
        self._group_widgets[group_id] = group_widget
        for file_path in files:
            if file_path in self.selection_state:
                group_widget.set_selection(file_path, self.selection_state[file_path])
        for file_path in group_widget.model.paths():
            self._request_thumbnail(file_path, group_widget)
        return group_widget

    def _dehydrate_group_slot(self, index: int):
        group_id, _files = self._page_group_items[index]
        widget = self._group_widgets.pop(group_id, None)
        if widget is None:
            return
        self._replace_group_slot(index, self._make_group_placeholder())

    def _render_page(self, page_index: int, keep_scroll: bool = False):
        """Render a page of groups."""
        logger.debug(f"DEBUG: _render_page called with page_index={page_index}, file_groups={len(self.file_groups) if self.file_groups else 0}")
        if hasattr(self, "_active_signals"):
            self._active_signals.clear()
        self._clear_group_slots()
        
        if not self.file_groups:
            logger.debug(f"DEBUG: No file_groups to render")
            self.groups_container.setVisible(False)
            return
        
        all_groups = list(self.file_groups.items())
        total = len(all_groups)
        logger.debug(f"DEBUG: Total groups: {total}")
        max_page = (total - 1) // self.groups_per_page if total else 0
        page_index = max(0, min(page_index, max_page))
        self.current_page = page_index
        
        start = page_index * self.groups_per_page
        end = min(total, start + self.groups_per_page)
        page_groups = all_groups[start:end]
        logger.debug(f"DEBUG: Rendering groups {start} to {end} ({len(page_groups)} groups)")
        
        self._update_pager()
        
        self._thumb_page_token = time.monotonic()
        self._pending_thumbnails.clear()
        self._thumbnail_total = 0
        self._thumbnail_loaded = 0
        if not keep_scroll:
            self._apply_remembered_quick_select(page_groups)
        self._page_group_items = list(page_groups)
        self._page_group_offset = start
        self._page_total_groups = total
        for _group_id, _files in page_groups:
            self.groups_layout.addWidget(self._make_group_placeholder())
        self.groups_container.setVisible(True)
        self.center_progress_container.setVisible(False)
        if not keep_scroll:
            self.scroll_area.verticalScrollBar().setValue(0)
        self.results_container.adjustSize()
        self._hydrate_visible_groups()
        
        self._update_page_status()
        logger.debug(
            "DEBUG: _render_page completed, live widgets=%s of %s",
            len(self._group_widgets),
            len(self._page_group_items),
        )
        
        self.results_container.update()
        self.scroll_area.update()
    
    def _page_count(self) -> int:
        return max(1, -(-len(self.file_groups or {}) // self.groups_per_page))

    def _update_pager(self):
        """Page picker and arrows for the current result count."""
        pages = self._page_count()
        self.page_combo.blockSignals(True)
        self.page_combo.set_total_pages(pages)
        if self.page_combo.count() != pages:
            self.page_combo.clear()
            self.page_combo.addItems([str(number) for number in range(1, pages + 1)])
        self.page_combo.setCurrentIndex(self.current_page)
        self.page_combo.blockSignals(False)
        self.prev_btn.setEnabled(self.current_page > 0)
        self.next_btn.setEnabled(self.current_page < pages - 1)

    def _update_page_status(self):
        parts = (
            getattr(self, "_results_summary", ""),
            f"Page {self.current_page + 1} of {self._page_count()}",
            self._quick_select_status(),
        )
        self.status_label.setText("   ·   ".join(part for part in parts if part))
        self.status_bar.setVisible(True)

    def _request_thumbnail(self, file_path: str, group_widget: GroupWidget):
        """Request thumbnail load for a file."""
        # Check cache
        if file_path in self.thumb_cache:
            pixmap = self.thumb_cache[file_path]
            aspect = self.thumb_aspects.get(file_path, 1.0)
            group_widget.set_thumbnail(file_path, pixmap, aspect)
            if file_path in self.metadata_cache:
                group_widget.set_metadata(file_path, self.metadata_cache[file_path])
            return
        if file_path in self._thumb_in_flight:
            return
        self._thumb_in_flight.add(file_path)
        
        # Check if this is a PDF/EPUB/MOBI/AZW3 file that needs loading status
        ext = os.path.splitext(file_path)[1].lower()
        is_document = ext in {'.pdf', '.epub', '.mobi', '.azw3'}
        
        if is_document and file_path in self._pending_thumbnails:
            self._pending_thumbnails[file_path] = True  # Mark as loading
            # Update status if we have document thumbnails to load
            if self._thumbnail_total > 0:
                # Count how many have started loading (marked as True)
                started_count = sum(1 for loading in self._pending_thumbnails.values() if loading)
                # Show progress: started loading / total
                detail = f"Loading previews {started_count}/{self._thumbnail_total}"
                summary = getattr(self, "_results_summary", "")
                self.status_label.setText(f"{summary}   ·   {detail}" if summary else detail)
        
        # Submit worker
        worker = ThumbnailWorker(file_path, 300, self._thumb_page_token, cache=self.persistent_cache)
        
        # Store signals to prevent GC
        if not hasattr(self, '_active_signals'):
            self._active_signals = set()
        
        # Connect signals (using QueuedConnection implicitly via lambda onto main thread)
        worker.signals.thumb_ready.connect(lambda p, pix, asp: self._on_thumb_ready(p, pix, asp, group_widget))
        worker.signals.meta_ready.connect(lambda p, m: self._on_meta_ready(p, m, group_widget))
        worker.signals.error.connect(lambda p, _m: self._thumb_in_flight.discard(p))
        
        # Keep the signals in a set for the duration of the page
        self._active_signals.add(worker.signals)
        
        self.thread_pool.start(worker)
    
    def _live_group_widget_for_path(self, path: str) -> Optional[GroupWidget]:
        """Find the currently mounted group row that still owns this file."""
        for widget in list(self._group_widgets.values()):
            try:
                if path in widget.files:
                    return widget
            except RuntimeError:
                continue
        return None

    def _on_thumb_ready(self, path: str, pixmap: QPixmap, aspect: float, group_widget: Optional[GroupWidget] = None):
        """Handle thumbnail ready signal."""
        self._thumb_in_flight.discard(path)
        logger.debug(f"DEBUG: _on_thumb_ready called for {os.path.basename(path)}, aspect={aspect:.2f}, pixmap size={pixmap.size().width()}x{pixmap.size().height()}, group_widget={group_widget is not None}")
        
        # Update thumbnail loading progress for PDF/EPUB/MOBI/AZW3 files
        ext = os.path.splitext(path)[1].lower()
        is_document = ext in {'.pdf', '.epub', '.mobi', '.azw3'}
        
        if is_document and path in self._pending_thumbnails:
            self._thumbnail_loaded += 1
            del self._pending_thumbnails[path]
            
            # Update status
            if self._thumbnail_total > 0:
                remaining = self._thumbnail_total - self._thumbnail_loaded
                if remaining > 0:
                    detail = f"Loading previews {self._thumbnail_loaded}/{self._thumbnail_total}"
                    summary = getattr(self, "_results_summary", "")
                    self.status_label.setText(f"{summary}   ·   {detail}" if summary else detail)
                else:
                    if self.file_groups:
                        total_pages = max(0, (len(self.file_groups) - 1) // self.groups_per_page) + 1
                        summary = getattr(self, "_results_summary", "")
                        page_label = f"Page {self.current_page + 1} of {total_pages}"
                        self.status_label.setText(f"{summary}   ·   {page_label}" if summary else page_label)
        
        # Check if stale - if group_widget is provided and still valid, always accept
        # Otherwise, check time difference (allow up to 60 seconds for slow loading)
        if group_widget is None:
            current_time = time.monotonic()
            time_diff = abs(current_time - self._thumb_page_token)
            if time_diff > 60.0:
                logger.debug(f"DEBUG: Thumbnail for {os.path.basename(path)} is stale (diff={time_diff:.2f}s), skipping")
                return
        
        # Cache
        self.thumb_cache[path] = pixmap
        self.thumb_aspects[path] = aspect
        if len(self.thumb_cache) > self.thumb_cache_max:
            oldest = next(iter(self.thumb_cache))
            del self.thumb_cache[oldest]
            self.thumb_aspects.pop(oldest, None)
        
        target = group_widget if group_widget in self._group_widgets.values() else None
        if target is None:
            target = self._live_group_widget_for_path(path)
        if target is None:
            return
        try:
            target.set_thumbnail(path, pixmap, aspect)
        except RuntimeError:
            pass
    
    def _on_meta_ready(self, path: str, meta: str, group_widget: Optional[GroupWidget] = None):
        """Handle metadata ready signal."""
        logger.debug(f"DEBUG: _on_meta_ready called for {os.path.basename(path)}, meta={meta}, group_widget={group_widget is not None}")
        self.metadata_cache[path] = meta
        if len(self.metadata_cache) > self.metadata_cache_max:
            oldest = next(iter(self.metadata_cache))
            del self.metadata_cache[oldest]
        
        target = group_widget if group_widget in self._group_widgets.values() else None
        if target is None:
            target = self._live_group_widget_for_path(path)
        if target is None:
            return
        try:
            target.set_metadata(path, meta)
        except RuntimeError:
            pass
    
    def _prev_page(self):
        if self.current_page > 0:
            self._render_page(self.current_page - 1)
    
    def _next_page(self):
        if self.file_groups:
            total = len(self.file_groups)
            max_page = (total - 1) // self.groups_per_page
            if self.current_page < max_page:
                self._render_page(self.current_page + 1)
    
    def _on_page_selected(self, index: int):
        """Handle page selection from combo box."""
        if index >= 0 and self.file_groups:
            self._render_page(index)
    
    def _refresh_display(self):
        """Refresh current page, preserving scroll position."""
        scroll_value = 0
        if hasattr(self, "scroll_area") and self.scroll_area:
            scroll_value = self.scroll_area.verticalScrollBar().value()
        self._render_page(self.current_page, keep_scroll=True)
        if hasattr(self, "scroll_area") and self.scroll_area:
            self.scroll_area.verticalScrollBar().setValue(scroll_value)
            self._hydrate_visible_groups()
    
    def _restore_scroll_anchor(self):
        """Restore scroll position after refresh."""
        if not self._scroll_anchor:
            return
        
        group_id, target_value = self._scroll_anchor
        self._scroll_anchor = None
        
        if hasattr(self, 'scroll_area') and self.scroll_area and group_id in self._group_widgets:
            widget = self._group_widgets[group_id]
            self.scroll_area.ensureWidgetVisible(widget)
            scroll_bar = self.scroll_area.verticalScrollBar()
            scroll_bar.setValue(target_value)
    
    def _apply_sorting(self, sort_value: str):
        """Apply sorting to results."""
        if not self.file_groups_raw:
            return
        self._sort_and_show(self.file_groups_raw, sort_value, reset_page=True)
    
    @Slot(str, bool)
    def _on_selection_changed(self, path: str, selected: bool):
        """Handle manual selection change from a group widget."""
        self.selection_state[path] = selected
        self._update_delete_ui()

    def _clear_selection(self):
        """Unselect all files marked for deletion."""
        self.selection_state.clear()
        self._quick_select_mode = None
        self._highlight_quick_select_mode(None)
        
        for widget in self._group_widgets.values():
            for path in widget.files:
                widget.set_selection(path, False)
        
        self._update_delete_ui()

    def mousePressEvent(self, event):
        if self._is_windows:
            super().mousePressEvent(event)
            return
        if event.button() == Qt.MouseButton.LeftButton:
            edge = self._get_resize_edge(event.pos())
            if edge:
                self._resize_edge_active = edge
                self._resize_start_pos = event.globalPos()
                self._resize_start_geom = self.geometry()
                event.accept()
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._is_windows:
            super().mouseMoveEvent(event)
            return
        edge = self._get_resize_edge(event.pos())
        if edge:
            if edge in ('left', 'right'): self.setCursor(Qt.CursorShape.SizeHorCursor)
            elif edge in ('top', 'bottom'): self.setCursor(Qt.CursorShape.SizeVerCursor)
            elif edge in ('top_left', 'bottom_right'): self.setCursor(Qt.CursorShape.SizeBDiagCursor)
            else: self.setCursor(Qt.CursorShape.SizeFDiagCursor)
        else:
            self.unsetCursor()

        if self._resize_edge_active:
            delta = event.globalPos() - self._resize_start_pos
            new_geom = QRect(self._resize_start_geom)
            
            if 'left' in self._resize_edge_active:
                new_geom.setLeft(self._resize_start_geom.left() + delta.x())
            if 'right' in self._resize_edge_active:
                new_geom.setRight(self._resize_start_geom.right() + delta.x())
            if 'top' in self._resize_edge_active:
                new_geom.setTop(self._resize_start_geom.top() + delta.y())
            if 'bottom' in self._resize_edge_active:
                new_geom.setBottom(self._resize_start_geom.bottom() + delta.y())
            
            if new_geom.width() >= self.minimumWidth() and new_geom.height() >= self.minimumHeight():
                self.setGeometry(new_geom)
            event.accept()
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        self._resize_edge_active = False
        super().mouseReleaseEvent(event)

    def _get_resize_edge(self, pos):
        margin = self._resize_border
        w, h = self.width(), self.height()
        x, y = pos.x(), pos.y()
        
        edge = []
        if x < margin: edge.append('left')
        elif x > w - margin: edge.append('right')
        if y < margin: edge.append('top')
        elif y > h - margin: edge.append('bottom')
        
        return '_'.join(edge) if edge else None

    def nativeEvent(self, event_type, message):
        """Use Windows hit testing so frameless chrome still supports native resize/snap."""
        if not self._is_windows:
            return super().nativeEvent(event_type, message)

        msg = ctypes.wintypes.MSG.from_address(int(message))
        wm_nchittest = 0x0084
        wm_nclbuttondown = 0x00A1
        wm_nclbuttonup = 0x00A2
        if msg.message in (wm_nclbuttondown, wm_nclbuttonup) and msg.wParam == self._win_ht_values["HTMAXBUTTON"]:
            # Hover reports HTMAXBUTTON so Windows 11 can show Snap Layouts. The click
            # itself is non-client, so maximize here instead of waiting for the Qt button.
            # Screen points from these messages are physical pixels; Qt geometry is logical.
            if msg.message == wm_nclbuttonup and hasattr(self, "custom_title_bar"):
                self.custom_title_bar._toggle_maximize()
            return True, 0

        if msg.message == 0x0083 and msg.wParam and self._snap_ready:  # WM_NCCALCSIZE
            # The window has a real frame so Windows can snap it. Claim that area for
            # our own chrome, except the part a maximized window hangs off the screen.
            if ctypes.windll.user32.IsZoomed(ctypes.wintypes.HWND(msg.hWnd)):
                client = ctypes.wintypes.RECT.from_address(msg.lParam)
                border_x, border_y = self._native_frame(msg.hWnd)
                client.left += border_x
                client.right -= border_x
                client.top += border_y
                client.bottom -= border_y
            return True, 0

        if msg.message != wm_nchittest:
            return super().nativeEvent(event_type, message)

        x = ctypes.c_short(msg.lParam & 0xFFFF).value
        y = ctypes.c_short((msg.lParam >> 16) & 0xFFFF).value
        pos = self._map_native_global(msg.hWnd, x, y)
        hit_test = self._native_hit_test(pos, self.mapToGlobal(pos))
        if hit_test is None:
            return super().nativeEvent(event_type, message)
        return True, hit_test

    def _map_native_global(self, hwnd, x: int, y: int) -> QPoint:
        """Map a WM_* screen point, in physical pixels, to Qt's logical pixels."""
        point = ctypes.wintypes.POINT(x, y)
        ctypes.windll.user32.ScreenToClient(ctypes.wintypes.HWND(hwnd), ctypes.byref(point))
        ratio = self.devicePixelRatioF() or 1.0
        return QPoint(int(point.x // ratio), int(point.y // ratio))

    @staticmethod
    def _native_frame(hwnd) -> Tuple[int, int]:
        """Thickness of the invisible resize frame, in physical pixels."""
        user32 = ctypes.windll.user32
        try:
            dpi = user32.GetDpiForWindow(ctypes.wintypes.HWND(hwnd))
            padding = user32.GetSystemMetricsForDpi(92, dpi)
            return (
                user32.GetSystemMetricsForDpi(32, dpi) + padding,
                user32.GetSystemMetricsForDpi(33, dpi) + padding,
            )
        except AttributeError:  # Before Windows 10
            return user32.GetSystemMetrics(32), user32.GetSystemMetrics(33)

    def _enable_native_snap(self):
        """Give the frameless window the styles Windows requires before it will snap."""
        if not self._is_windows or QApplication.platformName() != "windows":
            return
        user32 = ctypes.windll.user32
        hwnd = ctypes.wintypes.HWND(int(self.winId()))
        style = user32.GetWindowLongW(hwnd, -16)
        wanted = style | 0x00040000 | 0x00020000 | 0x00010000  # resize, minimize, maximize
        self._snap_ready = True
        if wanted != style:
            user32.SetWindowLongW(hwnd, -16, wanted)
            # Recalculate the frame only: no move, size, z-order or activation.
            user32.SetWindowPos(hwnd, None, 0, 0, 0, 0, 0x0020 | 0x0001 | 0x0002 | 0x0004 | 0x0010)

    def _fit_to_width(self):
        """Narrow the wide controls when the window sits in a small snap zone."""
        progress = max(240, min(700, self.width() - 120))
        self.center_status_label.setFixedWidth(progress)
        self.center_progress_bar.setFixedWidth(progress)
        if self._controls_compact:
            tight = self.width() < 900
            self.path_label.setVisible(not tight)
            self.path_list_widget.setMinimumWidth(140 if tight else 300)
            self.hash_mode_combo.setFixedWidth(204 if tight else 260)
        else:
            self.path_list_widget.setMinimumWidth(240)
            self.hash_mode_combo.setFixedWidth(max(300, min(504, self.width() - 176)))

    def _pointer_over_control(self, pos: QPoint) -> bool:
        """True when the point is on a footer or list control, not empty chrome."""
        widget = self.childAt(pos)
        while widget is not None and widget is not self:
            if isinstance(widget, (QPushButton, QComboBox, QListView, QListWidget, QScrollBar, ToggleSwitch)):
                return True
            widget = widget.parentWidget()
        return False

    def _native_hit_test(self, pos: QPoint, global_pos: QPoint):
        """Return Windows HT* codes for resize borders, caption drag, and snap layout."""
        if not self.rect().contains(pos):
            return None

        ht = self._win_ht_values
        over_control = self._pointer_over_control(pos)
        if not over_control and not (self.isMaximized() or self.isFullScreen()):
            margin = self._resize_border
            left = pos.x() < margin
            right = pos.x() >= self.width() - margin
            top = pos.y() < margin
            bottom = pos.y() >= self.height() - margin

            if top and left:
                return ht["HTTOPLEFT"]
            if top and right:
                return ht["HTTOPRIGHT"]
            if bottom and left:
                return ht["HTBOTTOMLEFT"]
            if bottom and right:
                return ht["HTBOTTOMRIGHT"]
            if left:
                return ht["HTLEFT"]
            if right:
                return ht["HTRIGHT"]
            if top:
                return ht["HTTOP"]
            if bottom:
                return ht["HTBOTTOM"]

        if hasattr(self, "custom_title_bar") and self.custom_title_bar.geometry().contains(pos):
            max_button_pos = self.custom_title_bar.max_btn.mapFromGlobal(global_pos)
            if self.custom_title_bar.max_btn.rect().contains(max_button_pos):
                return ht["HTMAXBUTTON"]

            title_bar_pos = self.custom_title_bar.mapFromGlobal(global_pos)
            child = self.custom_title_bar.childAt(title_bar_pos)
            if child in (self.custom_title_bar.min_btn, self.custom_title_bar.max_btn, self.custom_title_bar.close_btn):
                return ht["HTCLIENT"]
            return ht["HTCAPTION"]

        if over_control:
            return ht["HTCLIENT"]
        return None
    
    def changeEvent(self, event):
        """Handle window state changes (maximized/restored) to toggle rounded corners."""
        if event.type() == event.Type.WindowStateChange:
            is_maximized = self.isMaximized() or self.isFullScreen()
            if hasattr(self, "custom_title_bar"):
                self.custom_title_bar.set_maximized_state(is_maximized)
            if is_maximized:
                # Remove rounded corners when maximized/fullscreen
                self.setMask(QRegion())
            else:
                # Apply rounded corners when not maximized
                self._apply_rounded_corners()
        super().changeEvent(event)
    
    def resizeEvent(self, event):
        """Update the footer rows and the rounded-corner mask."""
        super().resizeEvent(event)
        self._fit_to_width()
        self._reflow_footer()
        if hasattr(self, "toast"):
            self._place_toast()
        if not (self.isMaximized() or self.isFullScreen()):
            self._apply_rounded_corners()
    
    def showEvent(self, event):
        """Enable snapping and rounded corners when the window is shown."""
        super().showEvent(event)
        self._enable_native_snap()
        if not (self.isMaximized() or self.isFullScreen()):
            self._apply_rounded_corners()
    
    def _apply_rounded_corners(self):
        """Apply rounded corners mask to the window."""
        if self._is_windows:
            try:
                # DWMWA_WINDOW_CORNER_PREFERENCE = 33
                # DWMWCP_ROUND = 2
                hwnd = self.winId()
                ctypes.windll.dwmapi.DwmSetWindowAttribute(
                    hwnd, 33, ctypes.byref(ctypes.c_int(2)), 4
                )
                if sys.getwindowsversion().build >= 22000:
                    return  # Windows 11 rounds the window, and squares it when snapped.
            except Exception:
                pass

        path = QPainterPath()
        rect = self.rect()
        path.addRoundedRect(rect, self._corner_radius, self._corner_radius)
        region = QRegion(path.toFillPolygon().toPolygon())
        self.setMask(region)

    def _fit_sort_combo(self):
        """Keep the sort control only as wide as the name it is showing."""
        text = self.sort_combo.currentText()
        width = self.sort_combo.fontMetrics().horizontalAdvance(text) + 48
        self.sort_combo.setFixedWidth(max(148, width))

    def _on_sort_text_changed(self, text: str):
        self._fit_sort_combo()
        self._reflow_footer()
        self._apply_sorting(text)

    def _fit_footer_button(self, button, text: str, pad: int = 28, floor: int = 72):
        """Size a footer button to its label so the words stay whole at any window width."""
        button.setFixedWidth(max(floor, button.fontMetrics().horizontalAdvance(text) + pad))

    def _fit_add_folder_button(self):
        """Keep Add folder wide enough for its label, padding, and focus ring."""
        if not hasattr(self, "add_btn"):
            return
        self.add_btn.ensurePolished()
        text_width = self.add_btn.fontMetrics().horizontalAdvance(self.add_btn.text())
        self.add_btn.setMinimumWidth(text_width + 44)

    def _load_groups_per_page(self) -> int:
        """Read the saved page size, falling back to the default when it is missing or invalid."""
        raw = self.settings.value("groups_per_page", DEFAULT_PAGE_SIZE)
        try:
            value = int(raw)
        except (TypeError, ValueError):
            value = DEFAULT_PAGE_SIZE
        return value if value in PAGE_SIZE_OPTIONS else DEFAULT_PAGE_SIZE

    def _sync_page_size_combo(self):
        if not hasattr(self, "page_size_combo"):
            return
        try:
            index = PAGE_SIZE_OPTIONS.index(self.groups_per_page)
        except ValueError:
            index = PAGE_SIZE_OPTIONS.index(DEFAULT_PAGE_SIZE)
        self.page_size_combo.blockSignals(True)
        self.page_size_combo.setCurrentIndex(index)
        self.page_size_combo.blockSignals(False)

    def _fit_page_size_combo(self):
        if not hasattr(self, "page_size_combo"):
            return
        widest = max(
            self.page_size_combo.fontMetrics().horizontalAdvance(self.page_size_combo.itemText(index))
            for index in range(self.page_size_combo.count())
        )
        self.page_size_combo.setFixedWidth(max(118, widest + 48))

    def _on_page_size_changed(self, index: int):
        """Rebuild the current page around the group the user was already looking at."""
        if not (0 <= index < len(PAGE_SIZE_OPTIONS)):
            return
        size = PAGE_SIZE_OPTIONS[index]
        if size == self.groups_per_page:
            return
        first_group = self.current_page * self.groups_per_page
        self.groups_per_page = size
        self.settings.setValue("groups_per_page", size)
        if self.file_groups:
            self._render_page(first_group // size)

    def _reflow_footer(self):
        """Wrap the footer onto as many rows as the current window width needs."""
        flow = getattr(self, "_footer_flow", None)
        if flow is None or not hasattr(self, "footer"):
            return
        width = self.footer.width()
        if width < 80:
            return
        height = flow.heightForWidth(width)
        if height > 0 and self.footer.height() != height:
            self.footer.setFixedHeight(height)

    def _update_delete_ui(self):
        """Update the delete and clear selection buttons based on state."""
        selected_count = sum(1 for v in self.selection_state.values() if v)
        self.delete_btn.setEnabled(selected_count > 0)
        if selected_count > 0:
            self.delete_btn.setText(f"Delete {selected_count}")
        else:
            self.delete_btn.setText("Delete selected")
        self._fit_footer_button(self.delete_btn, self.delete_btn.text(), pad=40, floor=120)
        self._reflow_footer()
        
        # Also update clear selection button
        if hasattr(self, 'clear_select_btn'):
            self.clear_select_btn.setEnabled(selected_count > 0)
    
    def _update_image_button_visibility(self):
        """Show Best and RAW only when the current results can use them."""
        buttons = getattr(self, "keep_buttons", {})
        has_groups = bool(self.file_groups)
        for mode, button in buttons.items():
            if mode in ("best_res", "keep_raw"):
                continue
            button.setEnabled(has_groups)
        if not has_groups:
            if hasattr(self, "keep_best_btn"):
                self.keep_best_btn.setVisible(False)
                self.keep_raw_btn.setVisible(False)
            self._reflow_footer()
            return

        has_applicable_images = False
        has_raw_mixed = False
        for _hash_val, files in self.file_groups.items():
            if len(files) < 2:
                continue
            img_files = [fp for fp in files if self.engine.is_image_file(fp)]
            if len(img_files) >= 2:
                has_applicable_images = True
            if has_applicable_images and has_raw_mixed:
                break
            if len(img_files) < 2:
                continue
            raw_files = [fp for fp in img_files if self.engine.is_raw_image_file(fp)]
            non_raw_files = [fp for fp in img_files if not self.engine.is_raw_image_file(fp)]
            if raw_files and non_raw_files:
                has_raw_mixed = True

        self.keep_best_btn.setVisible(has_applicable_images)
        self.keep_best_btn.setEnabled(has_applicable_images)
        self.keep_raw_btn.setVisible(has_raw_mixed)
        self.keep_raw_btn.setEnabled(has_raw_mixed)
        self._reflow_footer()

    def _update_scope_label(self, apply_all_pages: bool):
        """Keep quick-select scope wording aligned with the toggle state."""
        if hasattr(self, "scope_label"):
            self.scope_label.setText("All results" if apply_all_pages else "This page")

    def _quick_select_status(self) -> str:
        labels = {
            "newest": "Keeping newest",
            "oldest": "Keeping oldest",
            "best_res": "Keeping best quality",
            "keep_smallest": "Keeping smallest file",
            "keep_raw": "Keeping RAW",
        }
        return labels.get(self._quick_select_mode or "", "")

    def _set_keep_buttons_enabled(self, enabled: bool):
        for button in getattr(self, "keep_buttons", {}).values():
            button.setEnabled(enabled)

    def _highlight_quick_select_mode(self, mode: Optional[str]):
        """Visually mark the keep rule that later pages will follow."""
        for action_mode, button in getattr(self, "keep_buttons", {}).items():
            button.setProperty("quickSelected", action_mode == mode)
            button.style().unpolish(button)
            button.style().polish(button)
            button.update()

    def _apply_remembered_quick_select(self, page_groups: List[Tuple[str, List[str]]]) -> None:
        """Apply the current keep rule to a page that was not part of the last click."""
        mode = self._quick_select_mode
        if not mode or not page_groups:
            return
        if hasattr(self, "scope_toggle") and self.scope_toggle.isChecked():
            return
        # Coming back to a page must not undo what was changed there by hand.
        page_groups = [
            (group_id, files) for group_id, files in page_groups
            if not any(path in self.selection_state for path in files)
        ]
        if not page_groups:
            return
        needs_pixels = mode in ("best_res", "keep_raw")
        if needs_pixels:
            image_paths = [
                path
                for _group_id, files in page_groups
                for path in files
                if self.engine.is_image_file(path)
            ]
            if image_paths and not self.engine.dimensions_are_cached(image_paths):
                self._quick_select_async(mode, False, page_groups)
                return
        decisions = self.engine.compute_quick_select_decisions(
            self.file_groups,
            mode,
            False,
            page_groups,
        )
        for path, should_delete in decisions.items():
            self.selection_state[path] = should_delete
        for _group_id, files in page_groups:
            widget = self._live_group_widget_for_path(files[0])
            for path in files if widget else ():
                widget.set_selection(path, decisions.get(path, False))
        self._update_delete_ui()

    def _quick_select(self, mode: str):
        """Apply quick selection."""
        if not self.file_groups:
            return

        self._quick_select_mode = mode
        self._highlight_quick_select_mode(mode)
        apply_all = self.scope_toggle.isChecked()
        current_page_groups = None
        if not apply_all:
            # Mark the groups actually on screen. A page index taken from a
            # resorted dict can point at a different slice, so the click
            # changes nothing the user can see.
            if self._page_group_items:
                current_page_groups = list(self._page_group_items)
            else:
                all_items = list(self.file_groups.items())
                start = self.current_page * self.groups_per_page
                end = min(len(all_items), start + self.groups_per_page)
                current_page_groups = all_items[start:end]

        scope_groups = (
            {key: list(files) for key, files in current_page_groups}
            if current_page_groups is not None
            else {key: list(files) for key, files in self.file_groups.items()}
        )
        image_paths: List[str] = []
        needs_pixels = mode in ("best_res", "keep_raw")
        if needs_pixels:
            for files in scope_groups.values():
                image_paths.extend(path for path in files if self.engine.is_image_file(path))
        file_count = self._result_file_count(scope_groups)
        cached = self.engine.stats_are_cached(scope_groups) and (
            not needs_pixels or self.engine.dimensions_are_cached(image_paths)
        )
        heavy = file_count > BACKGROUND_FILE_LIMIT or (needs_pixels and len(image_paths) > 40)
        if cached or not heavy:
            try:
                decisions = self.engine.compute_quick_select_decisions(
                    self.file_groups,
                    mode,
                    apply_all,
                    current_page_groups,
                )
            except Exception as exc:
                logger.exception("Quick select failed")
                self.status_label.setText(f"Could not choose files: {exc}")
                return
            self._apply_quick_select_result(mode, decisions)
            return

        self._quick_select_async(mode, apply_all, current_page_groups)

    def _quick_select_async(self, mode: str, apply_all: bool, page_groups) -> None:
        """Resolve a keep rule off the UI thread, then mark the files."""
        self._quick_generation += 1
        generation = self._quick_generation
        self._set_keep_buttons_enabled(False)
        self.status_label.setText("Choosing files to keep…")
        groups_snapshot = {key: list(files) for key, files in self.file_groups.items()}
        page_snapshot = None
        if page_groups is not None:
            page_snapshot = [(key, list(files)) for key, files in page_groups]

        def work():
            return self.engine.compute_quick_select_decisions(
                groups_snapshot,
                mode,
                apply_all,
                page_snapshot,
            )

        def finish(payload: object) -> None:
            if not self._scan_active:
                self._update_image_button_visibility()
            if generation != self._quick_generation or self._scan_active:
                return
            status, decisions = payload
            if status != "ok" or not isinstance(decisions, dict):
                if self._results_summary:
                    self.status_label.setText(self._results_summary)
                return
            self._apply_quick_select_result(mode, decisions)

        self._run_background(work, finish)

    def _apply_quick_select_result(self, mode: str, decisions: Dict[str, bool]) -> None:
        """Apply keep/delete marks for one keep rule."""
        self._quick_select_mode = mode
        # Groups hidden while the rule was being worked out must stay unmarked.
        live = {path for files in (self.file_groups or {}).values() for path in files}
        decisions = {path: delete for path, delete in decisions.items() if path in live}
        for path, should_delete in decisions.items():
            self.selection_state[path] = should_delete

        for widget in list(self._group_widgets.values()):
            try:
                for path in widget.files:
                    if path in decisions:
                        widget.set_selection(path, decisions[path])
            except RuntimeError:
                continue

        self._highlight_quick_select_mode(mode)
        self._update_delete_ui()
        rule = self._quick_select_status()
        marked = sum(1 for should_delete in decisions.values() if should_delete)
        if marked:
            rule = f"{rule} · {marked} files marked"
        summary = self._results_summary or ""
        self.status_label.setText("   ·   ".join(part for part in (summary, rule) if part))
    
    def _delete_selected(self):
        """Delete selected files."""
        selected = [path for path, delete in self.selection_state.items() if delete]
        if not selected:
            return
        
        marked = set(selected)
        emptied = sum(1 for files in (self.file_groups or {}).values() if marked.issuperset(files))
        size = sum((self.engine.cached_file_stat(path) or (0,))[0] for path in selected)
        word = "file" if len(selected) == 1 else "files"
        message = f"{len(selected)} {word} ({format_byte_size(size)}) will move to the Recycle Bin."
        if emptied:
            groups = "1 group has" if emptied == 1 else f"{emptied} groups have"
            message += (
                f"\n\n<b style='color:{MD3_COLORS['error']}'>{groups} every copy marked.</b>"
                "\nNothing from there would be left in your folders."
            )
        dialog = CustomDialog(self, title="Delete marked files?", message=message, buttons=["Delete", "Cancel"])
        if dialog.exec() == "Delete":
            self._delete_paths(selected)

    def _delete_paths(self, paths: List[str]):
        """Move the given files to the Recycle Bin and drop them from the results."""
        if not paths:
            return
        try:
            import send2trash
            deleted_paths = set(paths)
            failed_paths = []

            try:
                # send2trash accepts a list of paths on Windows, which avoids one COM
                # file operation per file and is much faster for large selections.
                send2trash.send2trash(paths)
                deleted_count = len(paths)
            except Exception as batch_error:
                logger.warning("Batch delete failed, falling back to per-file delete: %s", batch_error)
                deleted_paths.clear()
                for path in paths:
                    if not os.path.exists(path):  # The batch got this far before it failed.
                        deleted_paths.add(path)
                        continue
                    try:
                        send2trash.send2trash(path)
                        deleted_paths.add(path)
                    except Exception as e:
                        logger.warning("Failed to delete %s: %s", path, e)
                        failed_paths.append(path)
                deleted_count = len(deleted_paths)
            failed_count = len(failed_paths)

            if not deleted_paths and failed_count:
                message = f"No files were deleted.\n{failed_count} files failed to delete."
                dialog = CustomDialog(self, title="Delete Failed", message=message, buttons=["OK"])
                dialog.exec()
                return

            def keep_duplicate_groups(groups):
                updated_groups = {}
                for group_id, files in groups.items():
                    remaining_files = [f for f in files if f not in deleted_paths]
                    if len(remaining_files) > 1:
                        updated_groups[group_id] = remaining_files
                return updated_groups

            if self.file_groups:
                self.file_groups = keep_duplicate_groups(self.file_groups)

            if self.file_groups_raw:
                self.file_groups_raw = keep_duplicate_groups(self.file_groups_raw)

            if deleted_paths:
                self.engine.forget_file_stats(list(deleted_paths))
                self.persistent_cache.remove_many(deleted_paths)
                threading.Thread(
                    target=lambda: self.persistent_cache.cleanup(max_days=30, vacuum=True),
                    daemon=True,
                ).start()
                for path in deleted_paths:
                    self.thumb_cache.pop(path, None)
                    self.thumb_aspects.pop(path, None)
                    self.metadata_cache.pop(path, None)

            for path in deleted_paths:
                self.selection_state.pop(path, None)
            for batch in self._hidden_stack:
                batch["groups"] = list(keep_duplicate_groups(dict(batch["groups"])).items())
            for path in failed_paths:
                self.selection_state[path] = True

            self._update_delete_ui()

            word = "file" if deleted_count == 1 else "files"
            if failed_count > 0:
                dialog = CustomDialog(
                    self, title="Some files were not deleted",
                    message=f"Moved {deleted_count} {word} to the Recycle Bin.\n"
                            f"{failed_count} could not be moved and are still marked.",
                    buttons=["OK"],
                )
                dialog.exec()

            if self.file_groups:
                current_sort = self.sort_combo.currentText()
                self.file_groups = self.engine.apply_sorting(
                    self.file_groups_raw,
                    current_sort,
                    group_by_type=False
                )
                self._results_summary = self._compose_results_summary(self.file_groups)
                self.status_label.setText(self._results_summary)
                self.status_bar.setVisible(True)
                total = len(self.file_groups)
                max_page = (total - 1) // self.groups_per_page if total else 0
                if self.current_page > max_page:
                    self.current_page = max_page
                self._refresh_display()
            else:
                self._results_summary = ""
                self._show_setup()
                if hasattr(self, "footer"):
                    self.footer.setVisible(False)
                self.page_combo.blockSignals(True)
                self.page_combo.set_total_pages(1)
                self.page_combo.clear()
                self.page_combo.addItem("1")
                self.page_combo.setCurrentIndex(0)
                self.page_combo.blockSignals(False)
                self.prev_btn.setEnabled(False)
                self.next_btn.setEnabled(False)
                self.file_groups = None
                self.file_groups_raw = None
            if not failed_count:
                self._show_toast(f"Moved {deleted_count} {word} to the Recycle Bin.")
        except ImportError:
            dialog = CustomDialog(self, title="Error", message="send2trash not available", buttons=["OK"])
            dialog.exec()


def main():
    """Main entry point."""
    _dbg = os.environ.get("CLONEWIPER_DEBUG", "").strip().lower()
    if _dbg in ("1", "true", "yes", "on"):
        logging.basicConfig(level=logging.DEBUG, format="%(levelname)s %(name)s: %(message)s")
    if not PYSIDE6_AVAILABLE:
        print("PySide6 not available. Please install: pip install PySide6")
        return 1
    
    print("Starting CloneWiper (Material 3)...")
    if sys.platform == 'win32':
        try:
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID('CloneWiper.App.1')
        except Exception:
            pass
    app = QApplication(sys.argv)
    app_icon = _load_app_icon()
    if app_icon is not None:
        app.setWindowIcon(app_icon)
    app.setStyle("Fusion")  # Modern look
    
    # Material Design 3 global styles
    app.setStyleSheet(f"""
        QWidget {{
            font-family: 'Roboto', 'Segoe UI', sans-serif;
        }}
        QMessageBox {{
            background-color: {MD3_COLORS['bg_subtle']};
            color: {MD3_COLORS['on_surface']};
            border: 2px solid {MD3_COLORS['outline']};
            border-radius: 12px;
        }}
        QMessageBox QLabel {{
            color: {MD3_COLORS['on_surface']};
            font-family: 'Roboto', 'Segoe UI', sans-serif;
            font-size: 14px;
        }}
        QMessageBox QLabel[objectName="qt_msgbox_label"] {{
            font-size: 18px;
            font-weight: 600;
            color: {MD3_COLORS['on_surface']};
            text-align: center;
        }}
        QMessageBox QLabel[objectName="qt_msgbox_informativelabel"] {{
            font-size: 13px;
            color: {MD3_COLORS['on_surface_variant']};
            text-align: center;
        }}
        QMessageBox QPushButton {{
            background-color: {MD3_COLORS['primary']};
            color: {MD3_COLORS['on_primary']};
            border: none;
            border-radius: 20px;
            padding: 8px 24px;
            font-family: 'Roboto', 'Segoe UI', sans-serif;
            font-size: 13px;
            font-weight: 600;
            min-width: 80px;
        }}
        QMessageBox QPushButtonBox {{
            alignment: center;
        }}
        QMessageBox QPushButton:hover {{
            background-color: {MD3_COLORS['primary_container']};
        }}
        QMessageBox QPushButton:pressed {{
            background-color: {MD3_COLORS['on_primary_container']};
        }}
        QMessageBox QLabel[objectName="qt_msgboxex_icon_label"] {{
            width: 0px;
            height: 0px;
            max-width: 0px;
            max-height: 0px;
        }}
    """)
    
    window = CloneWiperApp()
    window.show()
    # A force-quit can leave the previous session's thumbnails on disk.
    threading.Thread(target=window._discard_leftover_thumbnails, daemon=True).start()
    exit_code = app.exec()
    window.clear_thumbnail_cache()
    return exit_code


if __name__ == "__main__":
    sys.exit(main())



