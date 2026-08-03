"""``python -m gui``.

Failures before the Qt event loop exists have nowhere to print when the app is
launched with ``pythonw.exe`` -- no console, no traceback, just a window that
never appears.  So the import itself is guarded and any problem is shown in a
message box, falling back to stderr if even Qt is unavailable.
"""

from __future__ import annotations

import sys
import traceback


def _report_startup_failure(error: str) -> None:
    """Show a startup failure to a user who has no console to read."""
    try:
        from PySide6.QtWidgets import QApplication, QMessageBox

        app = QApplication.instance() or QApplication(sys.argv)
        QMessageBox.critical(None, "Laser-Cut Design Checker", error)
        del app
    except Exception:
        print(error, file=sys.stderr)


if __name__ == "__main__":
    try:
        from . import main
    except Exception:
        _report_startup_failure(
            "The application could not start.\n\n"
            "This usually means the Python environment is incomplete. "
            "From the project folder, run:\n\n"
            "    .venv\\Scripts\\python.exe -m pip install -e . PySide6-Essentials matplotlib\n\n"
            + traceback.format_exc()
        )
        raise SystemExit(1) from None

    raise SystemExit(main())
