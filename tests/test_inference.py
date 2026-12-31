import numpy as np
import pytest
import torch
import torch.nn.functional as F

from overmind import brain as b
from overmind import world as w


def test_visibility_and_memory_match_full_square_filters():
    hive = b.Hive(7, dreams=1)
    maps = torch.randint(256, hive.maps.shape, device=hive.device, dtype=torch.uint8)
    v = w.VIEW
    maps[:, [3, w.NEST_CHANNEL, w.SIGHT_CHANNEL]] = 0
    maps[0, 3, v, v] = 1
    maps[0, w.NEST_CHANNEL, -v - 1, -v - 1] = 1
    maps[1, w.SIGHT_CHANNEL, v, v + 25] = 90
    maps[1, w.SIGHT_CHANNEL, v + 90, v + 100] = 180
    hive.all_known.uniform_()
    expected = hive.all_known.clone()
    eyes = maps[:, [3, w.NEST_CHANNEL]].any(1, keepdim=True)
    seen = F.max_pool2d(eyes.float(), 2 * v + 1, stride=1)
    sight = maps[:, w.SIGHT_CHANNEL:w.SIGHT_CHANNEL + 1, v:-v, v:-v]
    for threshold, radius in ((90, w.MED_VIEW), (180, w.FAR_VIEW)):
        mask = F.max_pool2d((sight >= threshold).float(), 2 * radius + 1, stride=1, padding=radius)
        seen = torch.maximum(seen, mask)
    now = maps[:, :, v:-v, v:-v].float() * hive.brain.scale + hive.brain.shift
    transient = [*range(2, 9), *range(w.FIGHTER_CHANNEL, w.COMBAT_CHANNEL + 1), w.FERAL_CHANNEL]
    expected[:, transient] *= b.TRANSIENT_DECAY
    expected[:, :-1] = torch.where(seen.bool(), now, expected[:, :-1])
    expected[:, w.NEST_CHANNEL] = now[:, w.NEST_CHANNEL]
    expected[:, w.AGE_CHANNEL:w.FERAL_CHANNEL] = now[:, w.AGE_CHANNEL:w.FERAL_CHANNEL]
    expected[:, w.EGG_PROGRESS_CHANNEL] *= seen[:, 0]
    expected[:, w.NODE_ROLE_CHANNEL:-1] = now[:, w.NODE_ROLE_CHANNEL:]
    expected[:, -1:] = torch.maximum(expected[:, -1:] * b.FORGETTING, seen)
    assert torch.equal(hive._remember(maps), seen)
    assert torch.equal(hive.all_known, expected)


def test_inference_counts_sparse_slots_before_step():
    hive = b.Hive(3, device="cpu", islands=[101, 102])
    hive.set_learning(False)
    hive.since_thought = 0
    hive.worlds[0].u_alive.fill(False)
    hive.worlds[1].u_alive[::2] = False
    hive._step = lambda: None
    hive.all_actions.fill(-1)
    hive.tick()
    for i, s in enumerate(hive.worlds):
        assert hive.crowd[i] == s.u_alive.sum()
        assert np.array_equal(hive.all_actions[i] >= 0, s.u_alive)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph replay")
@torch.no_grad()
def test_cuda_replay_reads_current_weights_and_recurrent_inputs():
    hive = b.Hive(5, device="cuda", size="xxl", dreams=0)
    model = hive.brain.overmind
    block = model.temporal.layers[0]
    kv = torch.randn(len(model.temporal.layers), 2, 1, block.heads, block.max_window - 1,
                     block.head_dim, device=hive.device)
    for _ in range(4):
        with torch.autocast("cuda", torch.bfloat16):
            hive._forward_thought(hive.view, hive.recall, kv)
    assert hive._thought_graph.graph is not None
    model.worth.bias.add_(1)
    hive.view.normal_()
    hive.recall.normal_()
    kv.normal_()
    with torch.autocast("cuda", torch.bfloat16):
        actual = hive._forward_thought(hive.view, hive.recall, kv)
        expected = model(hive.view[None], hive.recall, kv_cache=kv, return_kv=True)
    torch.testing.assert_close(actual[:4], expected, rtol=0, atol=0)
    kv_valid = actual[4]
    assert kv_valid.dtype == torch.bool
    assert tuple(kv_valid.shape) == (len(hive.view), actual[3].shape[4])
    assert bool(kv_valid.all())


def test_regions_see_each_other_without_autocast():
    """PyTorch's evaluation shortcut once turned the learned distance bias into a mask that cut every region off."""
    import torch
    from overmind import brain as b
    torch.manual_seed(0)
    think = b.LoopedThinker(b.WIDTH)
    torch.nn.init.normal_(think.geometry.mix.weight)  # a newborn has no bias yet
    x = torch.randn(3, 17, b.WIDTH)
    with torch.no_grad():
        trained_like, played_like = think.train()(x), think.eval()(x)
    assert torch.allclose(trained_like, played_like, atol=1e-4)
