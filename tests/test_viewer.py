"""Exercise the viewer without opening a window or touching a user's saves."""

import numpy as np
import pygame
import pytest

from overmind import world as w
from overmind.brain import Hive
from overmind.chronicle import Chronicle, Frame
from overmind.viewer import Viewer


@pytest.fixture
def viewer(monkeypatch, tmp_path):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    try:
        yield Viewer(Hive(8), tmp_path)
    finally:
        pygame.quit()


def test_wipeout_before_first_thought_and_recovery():
    hive = Hive(1)
    hive.smite(64, 64, w.SIZE)
    hive.tick()
    assert hive.t == 0
    assert hive.world.u_alive.sum() == 2
    hive.tick()
    assert hive.t == 1


def test_events_capture_transfers_and_actual_hits():
    s = w.new_world(5)
    s.u_alive[:] = False
    s.c_kind[:] = s.occ[:] = 0
    s.terrain[:] = w.LAND
    assert w.seed_drone(s, 10, 10)
    assert w.seed_drone(s, 10, 11)
    assert not w.seed_drone(s, 10, 11)
    s.u_energy[0] = 0.9
    assert w.place_wild_critter(s, w.GRAZER, 11, 10)
    s.c_hp[0] = 0.1
    reward = np.zeros(w.MAX_UNITS, np.float32)
    w._unit_act(s, 0, w.SHARE, 0, reward)
    w._unit_act(s, 1, w.ATTACK, 0, reward)
    w._unit_act(s, 1, w.ATTACK, 0, reward)  # no target, no second hit
    assert s.events[0, 0] == 2
    assert s.events[1].tolist() == [w.GIFT, 1, 2, 10, 10, 10, 11, 0]
    assert s.events[2].tolist() == [w.HIT, 2, -1, 10, 11, 11, 10, w.GRAZER]
    assert s.u_energy[1] > 0.5
    assert s.c_kind[0] == w.NONE


def test_replay_freezes_world_and_restores_camera(viewer, monkeypatch):
    v = viewer
    s = v.hive.world
    # Arrange a starvation with a known position and a two-frame history.
    # Keep population above the spore threshold and prevent a random gift
    # from outranking starvation in the highlight list.
    y, x = np.argwhere((s.occ == 0) & (s.terrain == w.LAND))[0]
    assert w.seed_drone(s, int(y), int(x))
    monkeypatch.setattr(v.hive, "_sample", lambda logp: logp.argmax(1) * 0)
    s.u_energy[0] = -1
    v.advance()
    v.draw()
    clip = v.log.clips[0]
    assert clip.event[0] == w.FAMINE
    assert clip.track()[0] == (s.u_y[0], s.u_x[0])
    v.paused = True
    cam = v.cam.copy()
    before = s.food.copy()
    v.replay(clip)
    v.live(0.15)
    v.draw()
    assert s.clock[w.TICK] == 1 and np.array_equal(s.food, before)
    v.live(5)
    assert v.clip is None and v.paused and v.cam == cam and v.zoom == 1
    v.handle(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_n))
    v.live(0.2)
    v.live(0.2)
    assert s.clock[w.TICK] == 2 and v.paused


def test_follow_brush_and_outpost(viewer):
    v = viewer
    s = v.hive.world
    y, x = map(int, np.argwhere((s.occ == 0) & (s.terrain == w.LAND))[0])
    v.select_tool(8)
    v.use_tool_once(y, x)
    assert s.occ[y, x] > 0 and s.counters[w.SPORES] == 1
    v.select_tool(0)
    v.use_tool_once(y, x)
    assert v.watch == s.occ[y, x]
    v.draw()
    v.advance()
    assert v.zoom > 1 and v.watch != 0
    v.select_tool(11)
    v.use_tool_once(y, x)
    assert s.pher[2, y, x] == 1 and v.overlay == 1
    for v.overlay in range(5):
        v.draw()
    v.handle(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_c))
    assert s.challenge[0] == w.TEMPEST
    v.handle(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_i))
    assert v.overlay == 0
    v.home()
    assert not v.watch and v.zoom == 1


def test_highlights_are_bounded_and_do_not_reference_live_world():
    s = w.new_world(9)
    log = Chronicle()
    for tick in range(24):
        s.clock[w.TICK] = tick * 130
        s.events[0, 0] = 1
        s.events[1] = [w.GIFT, 1, 2, 10, 10, 10, 11, 0]
        log.record(Frame.capture(s))
    s.events[:] = 0
    assert len(log.clips) == 4 and len(log.clips[0].frames) == 19
    assert log.clips[0].event[0] == w.GIFT
