# -*- mode: python ; coding: utf-8 -*-

block_cipher = None

a = Analysis(
    ['main.py'],
    pathex=[],
    binaries=[],
    datas=[],
    hiddenimports=[
        'fcsparser',
        'optuna',
        'optuna.importance',
        'sklearn.mixture',
        'sklearn.metrics',
        'sklearn.utils._weight_vector',
        'sklearn.neighbors',
        'scipy.stats',
        'scipy.spatial',
        'scipy.linalg',
        'yaml',
        'matplotlib',
        'seaborn',
        'pandas',
        'numpy',
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        # 排除所有不需要的 Qt 库（我们是控制台应用！）
        'PyQt5', 'PyQt5.QtCore', 'PyQt5.QtGui', 'PyQt5.QtWidgets',
        'PySide6', 'PySide6.QtCore', 'PySide6.QtGui', 'PySide6.QtWidgets',
        'qtpy',
        # 排除其他不需要的大库（大幅减小 EXE 体积）
        'tkinter', 'IPython', 'jupyter', 'notebook', 'pytest',
        'sphinx', 'docutils', 'pygments',
        'dask', 'numba', 'llvmlite',
        'botocore', 'pyarrow', 'tables', 'sqlalchemy',
        'openpyxl', 'lxml', 'zmq',
        'cryptography', 'bcrypt', 'chardet',
        'win32com', 'pythoncom', 'pywintypes',
    ],
    noarchive=False,
    cipher=block_cipher,
)

pyz = PYZ(a.pure, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name='GateMate',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=True,
    icon=None,
    version=None,
)
