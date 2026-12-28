"""The shortcuts that keep editing fast on long projects give the same results as doing all the work."""

import copy
import json
import random
import threading

import pytest

from kangedit import autosave, history
from kangedit.captions import _WordFinder, delete_captions, build_captions, edit_caption, set_caption_speaker
from kangedit.models import Footage, OverlayClip, Project, TimelineClip, encode_project


def _words(n, step=0.4):
    return [{"s": round(i * step, 3), "e": round(i * step + 0.35, 3), "w": f"w{i}"} for i in range(n)]


def _project(n=200):
    p = Project()
    f = Footage("C:/clips/a.mp4", n * 0.4, 1920, 1080, 30.0, True)
    f.transcript = _words(n)
    p.footage[f.id] = f
    p.clips = [TimelineClip(f.id, 2.0, 6.0), TimelineClip(f.id, 20.0, 27.0)]
    return p, f


@pytest.mark.parametrize("in_order", [True, False])
def test_words_of_a_clip_are_found_as_by_going_through_all(in_order):
    rnd = random.Random(4)
    words = _words(300)
    if not in_order:
        rnd.shuffle(words)
    finder = _WordFinder()
    mids = [(w["s"] + w["e"]) / 2 for w in words]
    spans = [(a := rnd.uniform(-5, 125), a + rnd.uniform(0, 30)) for _ in range(200)]
    spans += [(mids[10], mids[40]), (mids[7], mids[7]), (500.0, 600.0)]      # exactly on a word, empty, past the end
    for a, b in spans:
        assert finder.between(words, a, b) == [k for k, m in enumerate(mids) if not (m < a or m >= b)]


def test_undo_steps_share_a_transcript_that_did_not_change():
    p, f = _project()
    p.checkpoint()
    p.clips[0].src_out = 5.0
    p.checkpoint()
    a, b = (s["footage"][f.id]["transcript"] for s in p._undo)
    assert a is b and a is not f.transcript and a[0] is not f.transcript[0]


def test_undo_and_redo_through_every_kind_of_transcript_change():
    """The words are changed in place: no undo step may change with them, however often it is gone back to."""
    p, f = _project()
    states = [copy.deepcopy(f.transcript)]
    changes = [lambda c: edit_caption(p, c[0], "one two three four five six seven"),
               lambda c: set_caption_speaker(p, c[:1], 2),
               lambda c: setattr(p.clips[0], "volume", 0.5),          # the words stay as they are
               lambda c: delete_captions(p, c[1:2]),
               lambda c: edit_caption(p, c[0], "short")]
    for change in changes:
        p.checkpoint()
        change(build_captions(p))
        states.append(copy.deepcopy(f.transcript))
    assert len({json.dumps(s) for s in states}) == len(changes)       # (one change left the words alone)
    for _ in range(3):
        for want in reversed(states[:-1]):
            assert p.undo() and f.transcript == want
        for want in states[1:]:
            assert p.redo() and f.transcript == want
    # A change made after going back leaves the other steps alone.
    for _ in range(3):
        p.undo()
    p.checkpoint()
    f.transcript[0]["w"] = "changed"
    del f.transcript[5:]
    for want in reversed(states[:3]):
        p.undo()
        if want is states[2]:
            assert f.transcript == want
    assert f.transcript == states[0]


def test_undo_brings_back_a_missing_transcript():
    p, f = _project()
    words, f.transcript = f.transcript, None
    p.checkpoint()
    f.transcript = words
    p.undo()
    assert f.transcript is None
    p.redo()
    assert f.transcript == _words(200)


def test_projects_are_encoded_and_hashed_as_before():
    p, f = _project()
    f.gps, f.path = [-8.65, 115.2], "C:/klip/pantai é ☀.mp4"
    data = p.to_dict()
    assert encode_project(data) == json.dumps(data, separators=(",", ":"))
    assert encode_project(data, sort_keys=True, separators=(", ", ": ")) == json.dumps(data, sort_keys=True)
    assert list(f.to_dict()) == list(Footage.__dataclass_fields__)
    assert f.to_dict()["transcript"] == f.transcript and f.to_dict()["transcript"][0] is not f.transcript[0]


def test_projects_saved_the_old_way_still_open(tmp_path):
    p, f = _project()
    path = tmp_path / ("old" + Project.FILE_EXT)
    path.write_text(json.dumps(p.to_dict(), indent=1), encoding="utf-8")
    assert Project.load(str(path)).to_dict() == p.to_dict()


@pytest.fixture
def window(qapp, monkeypatch):
    from kangedit.ui.main_window import MainWindow
    win = MainWindow()
    monkeypatch.setattr(win, "_schedule_audio", lambda *a, **k: None)
    yield win
    win._wait_autosave()
    win.project.dirty = False
    win.close()


@pytest.fixture
def slow_disk(monkeypatch):
    """Auto-saves wait here until `go` is set; `started` is set once one does."""
    started, go = threading.Event(), threading.Event()
    write = autosave.write_project

    def slow(path, data):
        started.set()
        assert go.wait(20)
        write(path, data)
    monkeypatch.setattr(autosave, "write_project", slow)
    yield started, go
    go.set()


def _saved(window, tmp_path):
    p, _ = _project()
    p.save(str(tmp_path / ("p" + Project.FILE_EXT)))
    window.set_project(p)
    window.a_autosave.setChecked(True)
    return p


def test_edits_during_an_autosave_are_not_lost(window, tmp_path, slow_disk):
    started, go = slow_disk
    p = _saved(window, tmp_path)
    p.clips[0].volume, p.dirty = 0.5, True
    window._autosave()
    assert started.wait(20)                          # still being written, and the window goes on
    p.clips[0].volume, p.dirty = 0.25, True
    window._autosave()                               # one at a time
    go.set()
    window._wait_autosave()
    assert p.dirty                                   # the later edit is still to be saved...
    assert Project.load(p.path).clips[0].volume == 0.5
    window._autosave()                               # ...by the next one
    window._wait_autosave()
    assert not p.dirty and Project.load(p.path).clips[0].volume == 0.25
    assert history.versions(p.path)


def test_a_failed_autosave_leaves_the_project_unsaved(window, tmp_path, monkeypatch):
    p = _saved(window, tmp_path)
    p.dirty = True

    def full(path, data):
        raise OSError("disk full")
    monkeypatch.setattr(autosave, "write_project", full)
    window._autosave()
    window._wait_autosave()
    assert p.dirty and "disk full" in window.lbl_status.text()


def test_saving_waits_for_a_running_autosave(window, tmp_path, slow_disk):
    started, go = slow_disk
    p = _saved(window, tmp_path)
    p.clips[0].volume, p.dirty = 0.5, True
    window._autosave()
    assert started.wait(20)
    p.clips[0].volume = 0.75
    threading.Timer(0.2, go.set).start()
    assert window.save_project()                     # the explicit save is written last
    assert not p.dirty and Project.load(p.path).clips[0].volume == 0.75


def test_playback_frames_do_not_copy_the_layers(window, monkeypatch):
    import numpy as np
    from kangedit.preview import Rendered
    p, f = _project()
    p.overlays = [OverlayClip(footage_id=f.id, start=0.0, src_in=1.0, src_out=5.0)]
    p.settings.fade_in = 2.0
    window.set_project(p)
    v = window.viewer
    assert len(v._look().overlays) == 1 and v._look(()).overlays == ()
    monkeypatch.setattr(v, "_overlay_shots", lambda: pytest.fail("copied the layers"))
    v._present(Rendered(np.zeros((540, 960, 4), np.uint8), 1.0, "a"))
    assert v.canvas.overlay_gain == pytest.approx(0.5) and len(v.canvas.overlay_boxes) == 1
