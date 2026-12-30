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
        yield Viewer(Hive(8, dreams=0), tmp_path)
    finally:
        pygame.quit()


def test_wipeout_before_first_thought_and_recovery():
    """Sandbox mode (episode_ticks=0) recovers cleanly via emergency spores even if smitten before thought 1."""
    hive = Hive(1, dreams=0, episode_ticks=0)
    hive.smite(64, 64, w.SIZE)
    for _ in range(3):
        hive.tick()
    assert hive.world.u_alive.sum() == 0 and hive.world.e_alive.sum() > 0
    for _ in range(100):
        hive.tick()
    assert hive.world.u_alive.sum() > 0


def test_events_capture_actual_hits():
    s = w.new_world(5)
    s.u_alive[:] = False
    s.c_kind[:] = s.occ[:] = 0
    s.terrain[:] = w.LAND
    assert w.seed_drone(s, 10, 10)
    assert not w.seed_drone(s, 10, 10)
    assert w.place_wild_critter(s, w.GRAZER, 11, 10)
    s.c_hp[0] = 0.1
    reward = np.zeros(w.MAX_UNITS, np.float32)
    w._unit_act(s, 0, w.ATTACK, 0, reward)
    w._unit_act(s, 0, w.ATTACK, 0, reward)  # no target, no second hit
    assert s.events[0, 0] == 1
    assert s.events[1].tolist() == [w.HIT, 1, -1, 10, 10, 11, 10, w.GRAZER]
    assert s.c_kind[0] == w.NONE


def test_replay_freezes_world_and_restores_camera(viewer, monkeypatch):
    v = viewer
    s = v.hive.world
    # Arrange a starvation with a known position and a two-frame history.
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
    assert s.occ[y, x] > 0
    v.select_tool(0)
    v.use_tool_once(y, x)
    assert v.watch == s.occ[y, x]
    v.draw()
    v.advance()
    assert v.zoom > 1 and v.watch != 0
    v.select_tool(11)
    v.use_tool_once(y, x)
    assert s.pher[2, y, x] == 1 and v.overlay == 1
    for v.overlay in range(6):
        v.draw()
    v.handle(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_c))
    assert s.challenge[0] == w.TEMPEST
    v.overlay = 4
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
        s.events[1] = [w.HIT, 1, -2, 10, 10, 10, 11, 0]
        log.record(Frame.capture(s))
    s.events[:] = 0
    assert len(log.clips) == 4 and len(log.clips[0].frames) == 19
    assert log.clips[0].event[0] == w.HIT


def test_every_body_and_the_brood_panel_draw(viewer):
    v = viewer
    s = v.hive.world
    s.clock[w.STALKERS_ON] = s.clock[w.OUTPOSTS_ON] = s.clock[w.GUARDIANS_ON] = 1
    s.store[0] = 30
    spots = iter(np.argwhere((s.occ == 0) & (s.terrain == w.LAND)).tolist())
    for kind in range(3):
        assert w._add_egg(s, kind, *next(spots), 100.0, 0)
    assert w.seed_drone(s, *next(spots), w.FIGHTER)
    for kind in (w.STALKER, w.GUARDIAN, w.BEHEMOTH):
        assert w.place_wild_critter(s, kind, *next(spots))
    s.n_alive[1], s.n_hp[1] = True, w.OUTPOST_HP
    s.n_y[1], s.n_x[1] = next(spots)
    for u in np.flatnonzero(s.u_alive):
        if max(abs(s.u_y[u] - s.core[0]), abs(s.u_x[u] - s.core[1])) > w.DROP_RADIUS + 1:
            s.u_cargo[u] = 1
            break
    v.advance()
    assert all(len(v.frame.bodies[name][0]) for name in ("egg", "fighter egg", "outpost egg", "outpost", "worker",
                                                        "hauler", "fighter", "grazer", "stalker", "guardian", "behemoth"))
    v.hive.moods[:] = 0.7  # a newborn is silent, and its calls must draw too
    for v.zoom in (1.0, 6.0):
        for v.overlay in range(6):
            v.draw()
    for y, x in ((s.e_y[0], s.e_x[0]), tuple(s.core), (s.n_y[1], s.n_x[1])):
        assert v.inspect(int(y), int(x))
    assert "Guardians" in v.message or "outposts" in v.message or "Stalkers" in v.message


def test_old_age_inspection_and_replay(viewer):
    s = viewer.hive.world
    s.u_age[0] = s.u_max_age[0] - 1
    card = viewer.inspect(int(s.u_y[0]), int(s.u_x[0]))
    assert f"{s.u_max_age[0]:,}" in card[1] and "1 tick" in card[1]
    viewer.advance()
    viewer.draw()
    assert viewer.log.clips[0].title == "Drone 1 died of old age"


def test_calls_can_be_shown_one_strain_at_a_time(viewer):
    v = viewer
    v.advance()
    v.hive.moods[:] = 0.7
    press = pygame.event.Event(pygame.KEYDOWN, key=pygame.K_k)
    seen = []
    for _ in range(w.STRAINS + 2):
        v.handle(press)
        assert v.overlay == 2
        seen.append(v.strain)
        v.draw()
    assert seen == [*range(w.STRAINS + 1), 0]


def test_human_colony_draws_inspects_and_camp_tool(viewer):
    v = viewer
    s = v.hive.world
    cy, cx = (25, 25) if not w._near_core(s, 25, 25, 20) else (100, 100)
    s.terrain[cy - 4:cy + 5, cx - 4:cx + 5] = w.LAND
    s.occ[cy - 4:cy + 5, cx - 4:cx + 5] = 0
    v.select_tool(12)  # Camp tool
    v.use_tool_once(cy, cx)
    assert s.clock[w.COLONIES_ON] == 1 and w.count_critters(s, w.CAMP) == 1
    v.advance()
    assert all(len(v.frame.bodies[name][0]) for name in ("camp", "settler", "soldier"))
    v.draw()
    camp_card = v.inspect(cy, cx)
    assert camp_card and "Stockpile" in camp_card[1]
    sy, sx = int(v.frame.bodies["settler"][0][0]), int(v.frame.bodies["settler"][1][0])
    gy, gx = int(v.frame.bodies["soldier"][0][0]), int(v.frame.bodies["soldier"][1][0])
    assert v.inspect(sy, sx) and v.inspect(gy, gx)


def test_starter_kit_mode_draws_rallies_instead_of_moods(viewer, monkeypatch):
    v, hive = viewer, viewer.hive
    hive.set_learning(False)
    v.advance()
    assert hive.kits_live
    s = hive.world
    y, x = int(s.n_y[0]), int(s.n_x[0])
    s.n_alive[1], s.n_role[1], s.n_brood[1], s.n_hp[1] = True, 1, 5, w.OUTPOST_HP
    s.n_y[1], s.n_x[1] = y + 6, x
    assert v.kit_status(1) == ["Starter-Kit pending"]
    hive.node_kit_active[0, 1] = hive.node_has_rally[0, 1] = True
    hive.node_last_review[0, 1] = 0
    hive.node_rally[0, 1, :, :, 0] = 0.8
    s.u_owner[np.flatnonzero(s.u_alive)[0]] = 1
    hive.unit_order[0, np.flatnonzero(s.u_alive)[0]] = 20, 30, 1  # its voice sends a drone there to fight
    assert hive.kit_rally_field(role=1)[..., 0].min() == np.float32(0.8)
    assert not hive.kit_rally_field(role=2).any() and not hive.kit_rally_field(role=0).any()
    monkeypatch.setattr(Hive, "tactical_moods", property(lambda _: pytest.fail("stale FiLM voice was shown")))
    monkeypatch.setattr(Hive, "moods", property(lambda _: pytest.fail("stale calls were shown")))
    texts, card = [], v.card
    monkeypatch.setattr(v, "card", lambda lines, *a: (texts.extend(lines), card(lines, *a)))
    v.overlay = 2
    for v.strain in range(w.STRAINS + 1):
        v.draw()
    assert "STARTER-KITS" in texts and any("1 Cerebrate rally" in t for t in texts)
    v.overlay = 4
    v.draw()
    s.occ[tuple(s.core)] = s.egg[tuple(s.core)] = 0  # look at the Core itself, not at a drone standing on it
    assert any("Starter-Kit" in line for line in v.inspect(*map(int, s.core)))
    hive.set_learning(True)
    assert v.kit_status(1) == []
