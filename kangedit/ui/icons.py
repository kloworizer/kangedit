"""The app and tray icons, from the PNGs scripts/make_icons.py renders out of kangedit/assets/*.svg, and the line
icons on the timeline's buttons."""

from __future__ import annotations

import sys
from pathlib import Path

from PySide6.QtCore import QByteArray, Qt
from PySide6.QtGui import QIcon, QPainter, QPixmap

ASSETS = Path(__file__).resolve().parent.parent / "assets"


def _from_pngs(prefix: str) -> QIcon:
    icon = QIcon()
    for png in sorted(ASSETS.glob(f"{prefix}_*.png")):
        icon.addFile(str(png))
    return icon


def app_icon() -> QIcon:
    return _from_pngs("icon")


def tray_icon() -> QIcon:
    """The full-colour icon, except in the macOS menu bar: a black mark the system tints for light / dark."""
    if sys.platform != "darwin":
        return app_icon()
    icon = _from_pngs("tray")
    icon.setIsMask(True)
    return icon


# Line icons on a 24 x 24 grid (SVG elements), drawn in the text colour.
TOOL_ICONS = {
    "undo": '<path d="M8 5 L4 9 L8 13"/><path d="M4 9 H14 A5 5 0 0 1 14 19 H9"/>',
    "redo": '<path d="M16 5 L20 9 L16 13"/><path d="M20 9 H10 A5 5 0 0 0 10 19 H15"/>',
    "move": '<path d="M3 12 H21"/><path d="M7 8 L3 12 L7 16"/><path d="M17 8 L21 12 L17 16"/>',
    # a clip that stays put while its picture slides inside it
    "slip": '<rect x="3" y="5" width="18" height="14" rx="2"/><path d="M8 12 H16"/><path d="M10 9.5 L7.5 12 L10 14.5"/>'
            '<path d="M14 9.5 L16.5 12 L14 14.5"/>',
    "magnet": '<path d="M5 4 H9 V12 A3 3 0 0 0 15 12 V4 H19 V12 A7 7 0 0 1 5 12 Z"/><path d="M5 8 H9"/>'
              '<path d="M15 8 H19"/>',
    "split": '<circle cx="6" cy="6" r="2.6"/><circle cx="6" cy="18" r="2.6"/><path d="M8.2 7.6 L20 17"/>'
             '<path d="M8.2 16.4 L20 7"/>',
    "delete": '<path d="M4 7 H20"/><path d="M9 7 V4 H15 V7"/><path d="M6 7 L7 20 H17 L18 7"/><path d="M10 11 V16"/>'
              '<path d="M14 11 V16"/>',
    # a level that comes up, holds and goes down
    "fade": '<path d="M3 19 L8 6 H16 L21 19 Z"/><path d="M8 6 V19"/><path d="M16 6 V19"/>',
    "fit": '<path d="M4 5 V19"/><path d="M20 5 V19"/><path d="M7.5 12 H16.5"/><path d="M10 9 L7.5 12 L10 15"/>'
           '<path d="M14 9 L16.5 12 L14 15"/>',
}


def tool_icon(name: str) -> QIcon:
    """A line icon for a toolbar button, sharp at any display scaling, dimmed when the button is disabled."""
    from PySide6.QtSvg import QSvgRenderer
    icon = QIcon()
    for mode, color in ((QIcon.Normal, "#d8dae0"), (QIcon.Disabled, "#5d6068")):
        svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24"><g fill="none" stroke="{color}" '
               f'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">{TOOL_ICONS[name]}</g></svg>')
        renderer = QSvgRenderer(QByteArray(svg.encode("ascii")))
        for size in (18, 27, 36, 54):
            pm = QPixmap(size, size)
            pm.fill(Qt.transparent)
            p = QPainter(pm)
            renderer.render(p)
            p.end()
            icon.addPixmap(pm, mode)
    return icon
