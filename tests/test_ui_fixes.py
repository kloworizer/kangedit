"""The window on a small screen, the start screen, one main button, the Clip panel without a clip, preview quality."""

import pytest
from kangedit.models import Footage, OverlayClip, Project, TimelineClip


@pytest.fixture
def window(qapp):
    from kangedit.ui.main_window import MainWindow
    w = MainWindow()
    yield w
    w.project.dirty = False
    w.close()


def _project(clips=1):
    p = Project()
    f = Footage("a.mp4", 60.0, 1920, 1080, 30.0, True)
    p.footage = {f.id: f}
    p.clips = [TimelineClip(f.id, 10.0 * k, 10.0 * k + 4.0) for k in range(clips)]
    return p


def _scale(qapp):
    from PySide6.QtGui import QFontMetrics
    return max(1.0, QFontMetrics(qapp.font()).horizontalAdvance("abcdefghijklmnopqrstuvwxyz") / 170)


def test_window_fits_a_1280_pixel_screen(window, qapp):
    """1920 x 1080 at 150 % scaling leaves 1280 x 720; also while the sound badge shows."""
    window.viewer.set_audio_pending(True)
    window.show()
    qapp.processEvents()
    hint = window.minimumSizeHint()
    # 1265 in the app's own style and font; the font the tests fall back to is a little wider.
    assert hint.width() <= 1300 * _scale(qapp) and hint.height() <= 690 * _scale(qapp), hint


def test_only_the_next_step_is_the_main_button(window):
    from PySide6.QtWidgets import QPushButton

    def blue():
        return [b for b in window.findChildren(QPushButton) if b.objectName() == "primary" and not b.isHidden()
                and not (b is window.viewer.canvas.start.btn_import and window.viewer.canvas.start.isHidden())]

    assert blue() == [window.viewer.canvas.start.btn_import]          # nothing yet: import
    window.set_project(_project(0))
    assert blue() == [window.btn_auto] and window.viewer.canvas.start.isHidden()
    assert "Auto Edit" in window.viewer.canvas.message
    window.set_project(_project(1))
    assert blue() == [window.btn_export]
    window.set_project(Project())
    assert not window.viewer.canvas.start.isHidden()


def test_files_dropped_on_the_viewer_are_imported(qapp, tmp_path):
    from PySide6.QtCore import QMimeData, QPointF, Qt, QUrl
    from PySide6.QtGui import QDropEvent
    from kangedit.ui.viewer import Canvas
    (tmp_path / "day").mkdir()
    for name in ("b.mp4", "day/a.jpg", "notes.txt"):
        (tmp_path / name).write_bytes(b"")
    md = QMimeData()
    md.setUrls([QUrl.fromLocalFile(str(tmp_path / n)) for n in ("b.mp4", "day", "notes.txt")])
    cv, got = Canvas(), []
    cv.files_dropped.connect(got.append)
    cv.dropEvent(QDropEvent(QPointF(5, 5), Qt.CopyAction, md, Qt.LeftButton, Qt.NoModifier))
    assert [[p.replace("\\", "/").rsplit("/", 1)[1] for p in ps] for ps in got] == [["b.mp4", "a.jpg"]]


def test_clip_panel_is_empty_until_a_clip_is_selected(window):
    ins = window.inspector
    p = _project(2)
    f = next(iter(p.footage))
    p.overlays = [OverlayClip(footage_id=f, start=0.0, src_in=1.0, src_out=3.0)]
    window.set_project(p)
    ins.set_clip(None)
    assert ins.groups and all(g.isHidden() for g in ins.groups) and not ins.lbl_hint.isHidden()
    ins.set_clip(p.clips[1])
    assert ins.lbl_hint.isHidden() and [g for g in ins.groups if g.isHidden()] == [ins.grp_view]
    ins.set_clip(p.overlays[0])
    assert {id(g) for g in ins.groups if g.isHidden()} == {id(g) for g in (ins.grp_view, ins.grp_edit,
                                                                          ins.grp_reframe, ins.grp_face)}
    ins.set_clip(None)
    assert all(g.isHidden() for g in ins.groups)
    assert ins.natural_width() > 200 and all(g.isHidden() for g in ins.groups)


def test_preview_quality(window, qapp):
    v = window.viewer
    window.set_project(_project(1))
    v.set_quality(540)
    assert v.preview_size() == (960, 540) and v._look().decode_h == 540
    v.quality_actions[1080].trigger()
    assert v.preview_size() == (1920, 1080) and v._look().decode_h == 1080
    assert v.btn_quality.text() == "1080p" and window.qs.value("preview_quality", 0, type=int) == 1080
    window.project.settings.resolution = "720p"
    assert min(v.preview_size()) == 720                               # never larger than the finished video
    window.project.settings.resolution = "1080p"
    v.set_quality(333)                                                # not a choice: ignored
    assert v.preview_short == 1080
    v.set_quality(540)


def test_more_menu_has_what_left_the_toolbar(window, monkeypatch):
    tp, calls = window.timeline, []
    items = [a.text().split("\t")[0] for a in tp.btn_more.menu().actions() if a.text()]
    for word in ("hook", "Other moment", "Link camera angles", "Lane heights"):
        assert any(word in t for t in items), items
    monkeypatch.setattr(window, "new_hook", lambda: calls.append("hook"))
    monkeypatch.setattr(window, "clip_action", lambda key, _cid: calls.append(key))
    tp.act_hook.trigger()
    tp.act_alt.trigger()
    assert calls == ["hook", "alt_moment"]


def test_icon_buttons_have_a_name_a_tooltip_and_a_picture(window):
    tp = window.timeline
    for b in (tp.btn_undo, tp.btn_redo, tp.btn_move, tp.btn_slip, tp.btn_magnet, tp.btn_split, tp.btn_delete,
              tp.btn_fade, tp.btn_fit):
        image = b.icon().pixmap(18, 18).toImage()
        drawn = any(image.pixelColor(x, y).alpha() for x in range(image.width()) for y in range(image.height()))
        assert b.accessibleName() and b.toolTip() and drawn, b.text()


def test_overlap_warning_is_short_and_explained(window):
    p = _project(2)
    p.clips[1].src_in, p.clips[1].src_out = 1.0, 5.0                  # the same moment again
    window.set_project(p)
    tp = window.timeline
    tp._sync_scroll()
    assert tp.lbl_overlap.text() == f"⚠ {len(tp.view._conflicts)}" and not tp.lbl_overlap.isHidden()
    assert "same footage" in tp.lbl_overlap.toolTip()


def test_numbers_use_the_systems_decimal_sign(qapp):
    from PySide6.QtCore import QLocale
    from kangedit.ui.theme import num
    before = QLocale()
    try:
        QLocale.setDefault(QLocale(QLocale.Indonesian, QLocale.Indonesia))
        assert num("0.25×") == "0,25×"
        QLocale.setDefault(QLocale(QLocale.English, QLocale.UnitedStates))
        assert num("4.00 s") == "4.00 s"
    finally:
        QLocale.setDefault(before)


def test_small_screen_gives_the_timeline_room(window, qapp):
    window.resize(1280, 720)
    window.show()
    for _ in range(3):
        qapp.processEvents()
    window._fit_panels()
    top, bottom = window.split.sizes()
    assert bottom >= (top + bottom) // 3 and top >= window.viewer.minimumSizeHint().height()
