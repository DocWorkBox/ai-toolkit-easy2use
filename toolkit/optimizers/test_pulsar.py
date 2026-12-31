"""Small, deterministic checks for Pulsar's tensor-level LR controller."""
import copy
import math

import pytest
import torch

from toolkit.optimizer import get_optimizer


def pulsar(params, lr=1e-4, **options):
    return get_optimizer(params, "pulsar", learning_rate=lr, optimizer_params=options)


def test_independent_tensor_rates_and_no_momentum_on_the_weight_step():
    a, b = (torch.nn.Parameter(torch.ones(4, 3)) for _ in range(2))
    opt = pulsar([a, b], target_update_ratio=0)
    for sign in (1, -1):
        before = b.detach().clone()
        a.grad = torch.ones_like(a)
        b.grad = torch.full_like(b, sign)
        opt.step()
    assert opt.state[a]["lr"].ndim == opt.state[b]["lr"].ndim == 0
    assert opt.state[a]["lr"] > 1e-4 > opt.state[b]["lr"]
    assert (b > before).all()
    assert a.grad is b.grad is None


def test_direction_ema_survives_an_outlier_without_accelerating_against_it():
    p = torch.nn.Parameter(torch.ones(3, 4))
    opt = pulsar([p], target_update_ratio=0)
    for _ in range(10):
        p.grad = torch.ones_like(p)
        opt.step()
    lr = opt.get_avg_learning_rate()
    p.grad = -torch.ones_like(p)
    opt.step()
    assert (opt.state[p]["direction_ema"] > 0).all()
    assert opt.get_avg_learning_rate() <= lr
    for _ in range(5):
        p.grad = torch.zeros_like(p)
        opt.step()
    assert opt.get_avg_learning_rate() <= lr
    assert opt.get_additional_logs()["pulsar/update_rms"] == 0


def test_clipped_zero_init_does_not_wind_up_lr_and_logs_actual_delta():
    p = torch.nn.Parameter(torch.zeros(32, 16))
    opt = pulsar([p])
    for _ in range(70):
        p.grad = torch.ones_like(p)
        opt.step()
    assert opt.get_avg_learning_rate() == pytest.approx(1e-4)
    assert torch.allclose(p, torch.full_like(p, -7e-4), atol=1e-8)
    logs = opt.get_additional_logs()
    assert logs["pulsar/clip_fraction"] == 1
    assert logs["pulsar/update_rms"] == pytest.approx(1e-5)
    assert 0 < logs["pulsar/snr"] <= 1
    assert opt.get_additional_logs() == logs
    opt.step()
    assert opt.get_additional_logs() == {}


def test_cap_still_per_row_and_can_reduce_lr_when_clipped():
    p = torch.nn.Parameter(torch.tensor([[0., 0.], [1., 1.]]))
    opt = pulsar([p])
    p.grad = torch.ones_like(p)
    opt.step()
    assert opt.get_additional_logs()["pulsar/clip_fraction"] == 0.5
    assert p[0].abs().mean().item() == pytest.approx(1e-5)
    assert (1 - p[1]).mean().item() == pytest.approx(1e-4, abs=1e-7)
    p.grad = -torch.ones_like(p)
    opt.step()
    assert opt.get_avg_learning_rate() < 1e-4


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_low_precision_history_does_not_erase_small_gradients(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    p = torch.nn.Parameter(torch.ones(128, 16, device=device))
    opt = pulsar([p], state_dtype="auto" if device == "cuda" else "fp16")
    for _ in range(100):
        p.grad = torch.full_like(p, 1e-3)
        opt.step()
    st = opt.state[p]
    assert st["direction_ema"].dtype == torch.float16
    for key in ("exp_avg_sq_row", "exp_avg_sq_col"):
        assert st[key].dtype == torch.float32
        assert st[key].mean().item() == pytest.approx(1e-6 * (1 - .999 ** 100), rel=1e-5)
    assert len([v for v in st.values() if torch.is_tensor(v) and v.shape == p.shape]) == 1


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_resume_keeps_controller_precision_and_reproduces_next_step(dtype):
    p = torch.nn.Parameter(torch.ones((3, 4), dtype=dtype))
    opt = pulsar([p], lr=1.23456e-4)
    for _ in range(4):
        p.grad = torch.full_like(p, 1e-4)
        opt.step()
    q = torch.nn.Parameter(p.detach().clone())
    resumed = pulsar([q], lr=1.23456e-4)
    resumed.load_state_dict(copy.deepcopy(opt.state_dict()))
    for key, value in opt.state[p].items():
        other = resumed.state[q][key]
        if torch.is_tensor(value):
            assert value.dtype == other.dtype and torch.equal(value, other), key
    for param, optimizer in ((p, opt), (q, resumed)):
        torch.manual_seed(81)
        param.grad = torch.full_like(param, -1e-5)
        optimizer.step()
    assert torch.equal(p, q)
    assert opt.get_additional_logs() == resumed.get_additional_logs()
    assert opt.get_learning_rates() == resumed.get_learning_rates()


def test_foreign_state_rejected_before_modifying_live_optimizer():
    p = torch.nn.Parameter(torch.ones(3, 4))
    old = get_optimizer([p], "singularity_group", learning_rate=1e-4)
    p.sum().backward()
    old.step()
    opt = pulsar([p])
    with pytest.raises(ValueError, match="Pulsar"):
        opt.load_state_dict(old.state_dict())
    assert not opt.state
    p.sum().backward()
    opt.step()
    assert opt.state[p]["step"] == 1
    with pytest.raises(ValueError, match="Singularity"):
        old.load_state_dict(opt.state_dict())
    assert "prev_update" in old.state[p]


@pytest.mark.parametrize("fused", [False, True])
def test_resume_restores_nondefault_controller_settings(fused):
    p = torch.nn.Parameter(torch.ones(2, 4))
    opt = pulsar([p], direction_decay=0.5, snr_decay=0.3, fused=fused)
    p.sum().backward()
    opt.step()
    q = torch.nn.Parameter(p.detach().clone())
    resumed = pulsar([q], fused=fused)
    resumed.load_state_dict(copy.deepcopy(opt.state_dict()))
    for param, optimizer in ((p, opt), (q, resumed)):
        (-param.sum()).backward()
        optimizer.step()
    for key in ("direction_ema", "alignment", "alignment_sq", "lr"):
        assert torch.equal(opt.state[p][key], resumed.state[q][key]), key


def test_groups_keep_independent_lrs_and_reject_invalid_settings():
    a, b, c = (torch.nn.Parameter(torch.ones(3, 4)) for _ in range(3))
    opt = pulsar([{"params": [a, b], "lr": 1e-4}, {"params": [c], "lr": 3e-4}])
    (a.sum() + c.sum()).backward()
    opt.step()
    assert opt.get_learning_rates() == pytest.approx([1e-4, 3e-4])
    assert opt.get_avg_learning_rate() == pytest.approx(2e-4)
    with pytest.raises(ValueError, match="lr_granularity"):
        pulsar([{"params": [b], "lr_granularity": "row"}])
    with pytest.raises(ValueError, match="eps"):
        pulsar([b], eps=0.0)


@pytest.mark.parametrize("fused", [False, True])
def test_fused_and_normal_steps_handle_vectors_and_convolutions(fused):
    params = [torch.nn.Parameter(torch.ones(shape)) for shape in ((), (4,), (2, 3, 3, 3))]
    opt = pulsar(params, fused=fused)
    sum(p.sum() for p in params).backward()
    assert (params[0].grad is None) == fused
    opt.step()
    assert all(p.grad is None and opt.state[p]["step"] == 1 for p in params)
    assert all((p < 1).all() for p in params)
    assert all(math.isfinite(x) for x in opt.get_additional_logs().values())


@pytest.mark.parametrize("key", ["direction_decay", "snr_decay"])
def test_invalid_decay_rejected(key):
    with pytest.raises(ValueError, match=key):
        pulsar([torch.nn.Parameter(torch.ones(2))], **{key: 1.0})
