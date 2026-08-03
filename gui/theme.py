"""Colours and the application stylesheet.

Kept in one module so the on-screen report, the preview plot and the exported
PDF can all be coloured from the same table -- a finding that is amber in the
window must be amber on the printout.
"""

from __future__ import annotations

# -- palette ---------------------------------------------------------------- #
BG = "#eef1f5"
CARD = "#ffffff"
TEXT = "#1b2733"
MUTED = "#64748b"
FAINT = "#94a3b8"
BORDER = "#dbe2ea"
ACCENT = "#2f6f9f"
ACCENT_DARK = "#245c85"

#: Severity colours, matching ``geometry_engine.visualize``.
SEVERITY = {
    "critical": "#8b0000",
    "error": "#d1495b",
    "warning": "#e8a33d",
    "info": "#8899aa",
}

GOOD = "#2e9e6b"


def score_colour(value: float) -> str:
    """Colour for a manufacturing score, on the same scale as the grades."""
    if value >= 90.0:
        return GOOD
    if value >= 75.0:
        return ACCENT
    if value >= 60.0:
        return SEVERITY["warning"]
    return SEVERITY["error"]


def severity_colour(name: str) -> str:
    """Colour for a severity name, tolerant of unknown values."""
    return SEVERITY.get(str(name).lower(), MUTED)


STYLESHEET = f"""
/* No background here on purpose: a blanket QWidget background would be
   repainted by every plain container nested inside a card, punching grey
   rectangles through the white panels.  Unstyled widgets stay transparent and
   inherit whatever surface they sit on. */
QWidget {{
    color: {TEXT};
    font-family: "Segoe UI", "Inter", sans-serif;
    font-size: 13px;
}}

QMainWindow, QDialog, QMessageBox {{ background: {BG}; }}

/* -- surfaces ----------------------------------------------------------- */
#Card {{
    background: {CARD};
    border: 1px solid {BORDER};
    border-radius: 10px;
}}

#TopBar {{
    background: {CARD};
    border-bottom: 1px solid {BORDER};
}}

#BottomBar {{
    background: {CARD};
    border-top: 1px solid {BORDER};
}}

/* -- type --------------------------------------------------------------- */
#AppTitle {{ font-size: 16px; font-weight: 600; }}
#AppSubtitle {{ font-size: 12px; color: {MUTED}; }}
#SectionLabel {{
    font-size: 11px;
    font-weight: 600;
    color: {FAINT};
    letter-spacing: 1px;
}}
#Verdict {{ font-size: 14px; font-weight: 600; }}
#Coord {{
    font-family: Consolas, "Cascadia Mono", monospace;
    font-size: 12px;
    color: {MUTED};
}}
#FileName {{ font-size: 13px; font-weight: 600; }}
#FilePath {{ font-size: 11px; color: {MUTED}; }}
#Muted {{ color: {MUTED}; }}

/* -- buttons ------------------------------------------------------------ */
QPushButton {{
    background: {CARD};
    border: 1px solid {BORDER};
    border-radius: 7px;
    padding: 8px 16px;
    color: {TEXT};
}}
QPushButton:hover {{ border-color: {ACCENT}; color: {ACCENT}; }}
QPushButton:pressed {{ background: {BG}; }}
QPushButton:disabled {{ color: {FAINT}; border-color: {BORDER}; }}

QPushButton#Primary {{
    background: {ACCENT};
    border: 1px solid {ACCENT};
    color: #ffffff;
    font-weight: 600;
}}
QPushButton#Primary:hover {{ background: {ACCENT_DARK}; border-color: {ACCENT_DARK}; }}
QPushButton#Primary:pressed {{ background: {ACCENT_DARK}; }}
QPushButton#Primary:disabled {{ background: {FAINT}; border-color: {FAINT}; }}

QPushButton#Tool {{
    padding: 5px 12px;
    min-width: 34px;
    font-size: 13px;
    font-weight: 600;
    color: {MUTED};
}}
QPushButton#Tool:hover {{ color: {ACCENT}; }}

QPushButton#Chip {{
    padding: 5px 12px;
    border-radius: 12px;
    font-size: 12px;
    color: {MUTED};
}}
QPushButton#Chip:checked {{
    background: {ACCENT};
    border-color: {ACCENT};
    color: #ffffff;
    font-weight: 600;
}}

/* -- drop zone ---------------------------------------------------------- */
#DropZone {{
    background: {CARD};
    border: 2px dashed {BORDER};
    border-radius: 16px;
}}
#DropZone[hot="true"] {{
    border-color: {ACCENT};
    background: #f2f8fc;
}}
#DropTitle {{ font-size: 20px; font-weight: 600; }}
#DropHint {{ font-size: 13px; color: {MUTED}; }}
#DropGlyph {{ font-size: 46px; color: {ACCENT}; }}

/* -- tabs --------------------------------------------------------------- */
QTabWidget::pane {{
    background: {CARD};
    border: 1px solid {BORDER};
    border-radius: 10px;
    top: -1px;
}}
/* The pane is drawn by the style, not inherited by the page inside it, so the
   page carries the surface colour itself. */
#TabPage {{ background: {CARD}; border-radius: 10px; }}
QTabBar::tab {{
    background: transparent;
    color: {MUTED};
    padding: 8px 18px;
    margin-right: 2px;
    border: 1px solid transparent;
    border-top-left-radius: 8px;
    border-top-right-radius: 8px;
    font-weight: 600;
}}
QTabBar::tab:selected {{
    background: {CARD};
    color: {TEXT};
    border-color: {BORDER};
    border-bottom-color: {CARD};
}}
QTabBar::tab:hover:!selected {{ color: {TEXT}; }}

/* -- text views --------------------------------------------------------- */
QTextBrowser, QPlainTextEdit {{
    background: {CARD};
    border: none;
    border-radius: 10px;
    padding: 4px 10px;
}}

/* -- scrollbars --------------------------------------------------------- */
QScrollBar:vertical {{
    background: transparent; width: 10px; margin: 4px 2px 4px 0;
}}
QScrollBar::handle:vertical {{
    background: #c8d2dd; border-radius: 5px; min-height: 30px;
}}
QScrollBar::handle:vertical:hover {{ background: {FAINT}; }}
QScrollBar:horizontal {{
    background: transparent; height: 10px; margin: 0 4px 2px 4px;
}}
QScrollBar::handle:horizontal {{
    background: #c8d2dd; border-radius: 5px; min-width: 30px;
}}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; width: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}

/* -- misc --------------------------------------------------------------- */
QProgressBar {{
    background: {BG};
    border: none;
    border-radius: 3px;
    height: 6px;
    text-align: center;
    color: transparent;
}}
QProgressBar::chunk {{ background: {ACCENT}; border-radius: 3px; }}

#Banner {{
    background: #fdf4e3;
    border: 1px solid #f0d7a4;
    border-radius: 8px;
    color: #7a5a12;
    padding: 8px 10px;
}}

QToolTip {{
    background: {TEXT};
    color: #ffffff;
    border: none;
    padding: 5px 8px;
    border-radius: 5px;
}}
"""
