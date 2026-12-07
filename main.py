"""LocalAI GUI entry point; logs are written to logs/localai.log."""
import logging
import os
import sys
import traceback
from pathlib import Path

# Nuitka's PySide6 plugin stores Qt plugins in PySide6/qt-plugins.
# In a standalone build Qt does not always discover that non-default path,
# so configure it before importing Qt or constructing QApplication.
_application_dir = Path(sys.argv[0]).resolve().parent
_qt_plugin_dir = _application_dir / 'PySide6' / 'qt-plugins'
_qt_platform_plugin_dir = _qt_plugin_dir / 'platforms'
if _qt_platform_plugin_dir.is_dir():
    os.environ['QT_PLUGIN_PATH'] = str(_qt_plugin_dir)
    os.environ['QT_QPA_PLATFORM_PLUGIN_PATH'] = str(_qt_platform_plugin_dir)

from PySide6.QtWidgets import QApplication, QMessageBox
from app.window import MainWindow


def main():
    base = Path(__file__).resolve().parent
    log_dir = base / 'logs'
    log_dir.mkdir(exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s %(levelname)s %(name)s: %(message)s',
        handlers=[logging.FileHandler(log_dir / 'localai.log', encoding='utf-8')],
        force=True,
    )
    app = QApplication(sys.argv)
    app.setApplicationName('LocalAI')
    try:
        window = MainWindow()
        window.show()
        return app.exec()
    except Exception:
        logging.getLogger(__name__).exception('Fatal application startup error')
        QMessageBox.critical(None, 'LocalAI startup error', traceback.format_exc())
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
