# -*- mode: python ; coding: utf-8 -*-
import os

from PyInstaller.utils.hooks import collect_all
from PyInstaller.utils.hooks import collect_data_files
from PyInstaller.utils.hooks import collect_dynamic_libs

# Qt SQL drivers, QML, and the ONNX GPU providers are collected by the blanket
# PySide6/onnxruntime scans, then warn about client libraries this app never loads.
_UNUSED_PLUGIN_MARKERS = (
    "/plugins/sqldrivers/",
    "/qml/",
    "onnxruntime_providers_cuda",
    "onnxruntime_providers_tensorrt",
    "qtquickshapesdesignhelpers",
)


def _drop_unused_plugins(entries):
    kept = []
    for entry in entries:
        blob = " ".join(str(part) for part in entry[:2]).replace("\\", "/").lower()
        if any(marker in blob for marker in _UNUSED_PLUGIN_MARKERS):
            continue
        kept.append(entry)
    return kept


datas = [('core', 'core'), ('icons\\favicon.ico', 'icons')]
binaries = []
hiddenimports = ['PySide6.QtCore', 'PySide6.QtGui', 'PySide6.QtWidgets', 'PIL', 'PIL.Image', 'imagehash', 'numpy', 'rawpy', 'send2trash', 'mutagen', 'mutagen.mp3', 'mutagen.flac', 'mutagen.mp4', 'mutagen.oggvorbis', 'mutagen.oggopus', 'fitz', 'pypdfium2', 'cv2', 'cv2.cuda']
datas += collect_data_files('PySide6')
datas += collect_data_files('PIL')
binaries += collect_dynamic_libs('PySide6')
tmp_ret = collect_all('fitz')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]
tmp_ret = collect_all('mutagen')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]
tmp_ret = collect_all('cv2')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]
datas = _drop_unused_plugins(datas)
binaries = _drop_unused_plugins(binaries)


a = Analysis(
    ['main.py'],
    pathex=[],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[os.path.join(SPECPATH, 'pyinstaller_hooks')],
    hooksconfig={},
    runtime_hooks=[],
    excludes=['PySide6.scripts.deploy_lib', 'PySide6.QtBluetooth', 'PySide6.QtDBus', 'PySide6.QtDesigner', 'PySide6.QtHelp', 'PySide6.QtLocation', 'PySide6.QtMultimedia', 'PySide6.QtMultimediaWidgets', 'PySide6.QtNfc', 'PySide6.QtOpenGL', 'PySide6.QtPositioning', 'PySide6.QtQml', 'PySide6.QtQuick', 'PySide6.QtQuickWidgets', 'PySide6.QtRemoteObjects', 'PySide6.QtSensors', 'PySide6.QtSerialPort', 'PySide6.QtSql', 'PySide6.QtSvg', 'PySide6.QtTest', 'PySide6.QtWebChannel', 'PySide6.QtWebEngine', 'PySide6.QtWebEngineCore', 'PySide6.QtWebEngineWidgets', 'PySide6.QtWebSockets', 'PySide6.QtXml', 'PySide6.QtXmlPatterns', 'torch', 'torchvision', 'torchaudio', 'tensorboard', 'matplotlib', 'jupyter', 'notebook', 'IPython', 'opencv', 'scipy', 'pandas', 'sklearn', 'skimage', 'tkinter', 'unittest', 'test', 'setuptools', 'pkg_resources', 'urllib3', 'requests'],
    noarchive=False,
    optimize=0,
)
a.binaries = _drop_unused_plugins(a.binaries)
a.datas = [entry for entry in _drop_unused_plugins(a.datas) if '__pycache__' not in entry[0]]
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name='CloneWiper',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=['icons\\favicon.ico'],
)
