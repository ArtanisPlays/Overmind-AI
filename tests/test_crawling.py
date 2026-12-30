import numpy as np
import pytest
import torch

from overmind import brain as b
from overmind import nursery
from overmind import offline as off
from overmind import world as w


@pytest.fixture
def hive():
    h = b.Hive(seed=3, dreams=0, size="standard", map_size=64, device="cpu", use_starter_kits=True)
    h.set_learning(False)
    h.tick()
    yield h
    h.pool.shutdown()


def settle(s, n=1, role=1):
    """Put a grown Cerebrate on open land in the corner region farthest from the Core."""
    y, x = (56 if s.n_y[0] < 32 else 8), (56 if s.n_x[0] < 32 else 8)
    s.terrain[y - 7:y + 7, x - 7:x + 7] = w.LAND
    s.n_alive[n], s.n_y[n], s.n_x[n], s.n_hp[n] = True, y, x, w.OUTPOST_HP
    s.n_role[n], s.n_brood[n], s.n_age[n], s.store[0] = role, 7, 500, 8.0
    return y, x


def test_places_default_to_staying_and_never_point_at_unknown_or_blocked_regions():
    torch.manual_seed(0)
    om = b.Overmind("standard")
    n, regions = 5, 16
    here = torch.tensor([0, 3, 7, 9, 15])
    passable = torch.zeros((n, regions), dtype=torch.bool)
    passable[:, 5] = True
    args = torch.randn(n, 256), torch.randn(n, regions, 256), torch.randn(n, b.NODE_KIT_FEAT_DIM), torch.randn(n, b.GRADE_MEM_DIM)
    logp = om.place_logp(*args, here, passable)
    assert (logp.argmax(1) == here).all()
    assert torch.allclose(logp.exp().sum(1), torch.ones(n))
    allowed = passable.clone()
    allowed[torch.arange(n), here] = True
    assert (logp[~allowed] < -1e8).all() and (logp[allowed] > -20).all()
    (-logp[torch.arange(n), 5].sum()).backward()
    assert om.place_query[-1].weight.grad.abs().sum() > 0  # learns although it starts at zero


def test_only_crawling_brains_move_and_minds_get_their_order(hive):
    s = hive.world
    y, x = settle(s)
    dest = ((y // 16 + 2) % 4) * 4 + x // 16
    hive.node_dest[0, 1] = dest
    with torch.no_grad():
        for mind in hive.brain.minds:
            mind.step.weight.zero_()
            mind.step.bias.copy_(torch.eye(9)[3] * 5)  # always east
    hive._steer_cerebrates(1)
    assert not s.n_pull.any()
    hive.crawl = True
    hive._steer_cerebrates(1)
    assert tuple(s.n_pull[1]) == (0.0, 1.0) and not s.n_pull[2:].any()
    nodes, land, body, brood = hive._mind_inputs(1)
    assert nodes == [(0, 1)] and land.shape == (1, len(b.MIND_CHANNELS), 9, 9) and brood.tolist() == [0]
    assert body[0, 3] == 1 and torch.sign(body[0, 0]) == np.sign(dest // 4 * 16 + 8 - y)
    hive.node_dest[0, 1] = (y // 16) * 4 + x // 16  # already there
    assert not hive._mind_inputs(1)[2][0, :4].any()


def test_sight_is_centred_on_the_cerebrate_and_blocked_beyond_the_edge(hive):
    s = hive.world
    settle(s)
    s.n_y[1], s.n_x[1] = 2, 30
    hive.fine_view[0] = 0
    hive.fine_view[0, 1, 0, 7] = 0.7  # grass right where it stands
    _, land, _, _ = hive._mind_inputs(1)
    assert land[0, 1, 4, 4] == pytest.approx(0.7) and land[0, 1].count_nonzero() == 1
    assert (land[0, 0, :4] == 1).all() and not land[0, 0, 4:].any()


def test_turning_a_situation_turns_order_and_steps_alike():
    step = torch.arange(9)
    way = torch.tensor(b.MIND_STEPS, dtype=torch.float32)
    body = torch.cat((way, torch.zeros(9, b.MIND_SCALARS - 2)), 1)
    land = torch.zeros(9, 1, 9, 9)
    for i, (dy, dx) in enumerate(b.MIND_STEPS):
        land[i, 0, 4 + 3 * dy, 4 + 3 * dx] = 1
    for quarter in range(4):
        for flip in (False, True):
            land2, body2, step2 = nursery.turn(land, body, step, quarter, flip)
            assert torch.equal(way[step2], body2[:, :2])
            for i, (dy, dx) in enumerate(way[step2].int().tolist()):
                assert land2[i, 0, 4 + 3 * dy, 4 + 3 * dx] == 1
            assert sorted(step2.tolist()) == list(range(9))


def test_older_brains_keep_their_cerebrates_still(tmp_path, hive):
    path = tmp_path / "old.pt"
    hive.save_brain(path)
    data = torch.load(path, weights_only=True)
    assert data["crawl"] is False
    data["version"] = 24
    del data["crawl"]
    data["brain"] = {k: v for k, v in data["brain"].items() if not k.startswith(("minds.", "overmind.place_"))}
    torch.save(data, path)
    hive.crawl = True
    hive.load(path, weights_only=True)
    assert hive.crawl is False
    hive.crawl = True
    hive.save_brain(path)
    assert b.read_checkpoint(path, "cpu")["crawl"] is True


def test_nursery_grades_obedience_and_death(tmp_path, hive):
    path = tmp_path / "brain.pt"
    hive.save_brain(path)
    nest = nursery.Nursery(path, [1, 2], 64, "cpu")
    try:
        nest.tick()
        for s in nest.worlds:
            settle(s)
        lived = nest.live(6)
        assert lived is not None and set(lived["brood"]) == {0}
        assert len({len(v) for v in lived.values()}) == 1
        assert np.isfinite(lived["advantage"]).all() and ((lived["step"] >= 0) & (lived["step"] < 9)).all()
        step = dict(keys=[(0, 1, 7, 0)], worth=np.zeros(1), reward=np.zeros(1), died=np.array([False]))
        fatal = {**step, "died": np.array([True])}
        extra = {k: np.zeros(1) for k in ("land", "body", "brood", "step", "logp", "instinct", "gain", "moved", "far")}
        values = [np.array([10.0])] * 3 + [np.array([8.0])] * 3
        graded = nest._grade([{**extra, **s} for s in (dict(step), dict(step), fatal)] + [None] * 3, values)
        assert graded["advantage"][::-1].argmin() == 2 and graded["advantage"][0] == pytest.approx(-nursery.SCALE * 200)
        assert (graded["advantage"] < 0).all()  # the blame reaches the decisions that led there
    finally:
        nest.pool.shutdown()


def test_the_overmind_learns_where_to_send_cerebrates(tmp_path, hive):
    """Recorded orders reach training, good places become likelier and the trained brain may crawl."""
    path, shard, out = tmp_path / "brain.pt", tmp_path / "s.pt", tmp_path / "out.pt"
    hive.crawl = True
    hive.save_brain(path)
    real, roomy = off._RecordingHive._order_places, off._RecordingHive._roomy_regions
    try:
        off._RecordingHive._roomy_regions = lambda self, wi, ni: np.ones(16, bool)
        def with_cerebrate(self, pending, whole, regions):  # young hives have none, so pretend the Core can be sent
            real(self, [(p[0], 1, *p[2:]) for p in pending], whole, regions)
            self.node_dest[:, 0], self.node_places[:, 0] = self.node_dest[:, 1], self.node_places[:, 1]
        off._RecordingHive._order_places = with_cerebrate
        meta = off.record_shard(path, shard, seeds=[1, 2, 3], thoughts=16, map_size=64, device="cpu", log_every=0,
                                place_explore=1.0, use_starter_kits=True)
    finally:
        off._RecordingHive._order_places, off._RecordingHive._roomy_regions = real, roomy
    assert meta["crawl"] and meta["place_explore"] == 1.0
    archive = off.ReplayArchive([shard], chunk_len=8)
    assert archive.has_orders and (archive.shards[0]["kit_dest"] >= 0).all()
    batch = archive.sample_batch(3, np.random.default_rng(0), torch.device("cpu"), cold_start_prob=1.0)
    torch.manual_seed(0)
    om = b.Overmind("standard")
    opt = torch.optim.Adam(om.parameters(), 1e-3)
    losses = []
    for _ in range(30):
        loss, metrics = off.awr_loss(om, batch, use_awr=False, fc_input_dropout=0.0)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(om.parameters(), 1.0)  # as in training
        opt.step()
        losses.append(metrics["place"])
    assert np.median(losses[-8:]) < 0.5 * losses[0]
    off.train_xxl_awr([shard], path, out, size="standard", phase1_steps=1, phase2_steps=1, grad_accum=1, batch_size=2,
                      chunk_len=8, device="cpu", final_calibration=False)
    assert b.read_checkpoint(out, "cpu")["crawl"] is True


def test_cerebrates_are_only_sent_where_they_can_settle(hive):
    s = hive.world
    settle(s)
    free = hive._roomy_regions(0, 1).reshape(4, 4)
    for ry in range(4):
        for rx in range(4):
            far = np.hypot(ry * 16 + 8 - s.n_y[0], rx * 16 + 8 - s.n_x[0])
            assert free[ry, rx] == (far >= w.CEREBRATE_MIN_SEP)
    assert free[s.n_y[1] // 16, s.n_x[1] // 16]  # its own place doesn't count against it
