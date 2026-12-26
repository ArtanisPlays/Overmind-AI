import torch

from evaluate import Trial, evaluate
from overmind import world as w
from overmind.brain import Hive


def test_trial_retains_forecaster_without_copying_worlds(tmp_path):
    source = Hive(15, dreams=1)
    source.tick()
    assert source.worlds[1].drill[0] > 0
    with torch.no_grad():
        source.seer.net[-1].bias.fill_(2.5)
    path = tmp_path / "source.pt"
    source.save(path)
    trial = Trial(path, [100, 101, 102], seed=5)
    assert not trial.learning
    assert trial.world is trial.worlds[0]
    assert all(not s.drill[0] and not s.clock[w.TICK] for s in trial.worlds)
    assert not trial.recall.any() and not trial.seer.written
    assert torch.equal(trial.seer.net[-1].bias, source.seer.net[-1].bias)
    assert not trial.all_known.any()
    trial.reveal_at_start()
    assert (trial.all_known[:, -1] == 1).all()
    assert not trial.recall.any()
    trial.tick()
    assert (trial.all_known[:, -1] < 1).any()  # unseen tiles age immediately
    trial.pool.shutdown()
    result = evaluate(path, ticks=9, islands=[100, 101], seed=5)
    assert [row["island"] for row in result["islands"]] == [100, 101]
    assert result["size"] == "standard"
    assert not result["reveal_at_start"]
    assert result["regional_saturation_96"] is None
    assert 0 <= result["regional_saturation_final"] <= 1
    assert result["candidate_spectral_radius"] > 0
    assert result["mean_population"] > 0
    for row in result["islands"]:
        assert 0 <= row["below_worker_cost"] <= 1
        assert row["egg_spend"] >= 0
        assert 0 <= row["delivered"] <= row["gathered"] + 1e-5
        assert sum(q["drone_ticks"] for q in row["squads"].values()) == w.START_DRONES * 9
        assert sum(q["designed_ticks"] for q in row["squads"].values()) == 0
        assert sum(q["aged_out"] for q in row["squads"].values()) == row["old age"]
    control = evaluate(path, ticks=96, islands=[100], seed=5, reveal=True)
    assert control["reveal_at_start"]
    assert control["regional_saturation_96"] == control["regional_saturation_final"]
