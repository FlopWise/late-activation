import inspect
import types

import torch

from visual_rl.training import nft as nft_module
from visual_rl.diagnostics.heldout_eval import adapter_weight, vendi
from visual_rl.training.image import IntervalImagePolicy
from visual_rl.training.nft import trainable_slots

SCHEDULE = torch.tensor([1.0, 0.96, 0.913, 0.858, 0.79, 0.707, 0.602, 0.465, 0.278, 0.009, 0.0])


def config(interval=None):
    options = {} if interval is None else {"adapter_interval": interval}
    return types.SimpleNamespace(algorithm=types.SimpleNamespace(options=options))


def test_objective_preparation_builds_no_graph():
    # a graph over every training item ran a 178 GB card out of memory (11-01)
    source = inspect.getsource(nft_module)
    assert "@torch.no_grad()\ndef prepare_nft_objective" in source


def test_all_steps_without_an_interval():
    assert trainable_slots(config(), SCHEDULE, "cpu").tolist() == list(range(10))


def test_steps_inside_the_interval():
    assert trainable_slots(config([0.3, 0.85]), SCHEDULE, "cpu").tolist() == [4, 5, 6, 7]
    assert trainable_slots(config([0, 0.5]), SCHEDULE, "cpu").tolist() == [7, 8, 9]


def test_default_selection_consumes_the_same_random_numbers():
    allowed = trainable_slots(config(), SCHEDULE, "cpu")
    first = allowed[torch.randperm(len(allowed), generator=torch.Generator().manual_seed(1))[:4]]
    second = torch.randperm(10, generator=torch.Generator().manual_seed(1))[:4]
    assert first.tolist() == second.tolist()


class Transformer:
    def __init__(self):
        self.enabled = True

    def disable_adapter(self):
        transformer = self

        class Context:
            def __enter__(self):
                transformer.enabled = False

            def __exit__(self, *_):
                transformer.enabled = True

        return Context()


def test_policy_uses_the_base_model_outside_the_interval():
    policy = IntervalImagePolicy.__new__(IntervalImagePolicy)
    policy.low, policy.high = 0.3, 0.85
    policy.adapter = types.SimpleNamespace(transformer=Transformer())
    seen = []
    parent = IntervalImagePolicy.__mro__[1]
    original = parent._predict
    parent._predict = lambda self, state, sigma, rows, *, rollout: seen.append(self.adapter.transformer.enabled)
    try:
        for t in (1.0, 0.86, 0.84, 0.5, 0.31, 0.29):
            policy._predict(None, torch.tensor([t]), None, rollout=False)
    finally:
        parent._predict = original
    assert seen == [False, False, True, True, True, False]
    assert policy.adapter.transformer.enabled


def test_vendi_counts_distinct_samples():
    assert abs(vendi(torch.eye(4)) - 4) < 1e-6
    same = torch.nn.functional.normalize(torch.ones(4, 3), dim=-1)
    assert abs(vendi(same) - 1) < 1e-6


def test_adapter_weight_schedules():
    gate = adapter_weight("0:0.96:1")
    assert gate(0.5) == 1 and gate(0.97) == 0
    assert adapter_weight("0:0.96:1:0.5")(0.97) == 0.5
    ramp = adapter_weight("ramp:0.9:0.98")
    assert ramp(0.99) == 0 and ramp(0.85) == 1 and abs(ramp(0.94) - 0.5) < 1e-9
    aig = adapter_weight("aig:2")
    assert aig(1.0) == 0 and aig(0.0) == 1 and abs(aig(0.5) - 0.25) < 1e-12


def test_merged_policy_matches_the_velocity_gate():
    peft = __import__("pytest").importorskip("peft")
    from visual_rl.diagnostics.heldout_eval import merged_policy, restore_adapter, schedule_policy

    torch.manual_seed(0)
    net = peft.get_peft_model(torch.nn.Sequential(torch.nn.Linear(8, 8)), peft.LoraConfig(r=2, lora_alpha=4, target_modules=["0"]))
    for name, p in net.named_parameters():
        if "lora_B" in name:
            p.data.normal_()
    base_weight = net.base_model.model[0].weight.detach().clone()

    def predict(state, sigma, rows):
        return net(state)

    predict.adapter = types.SimpleNamespace(transformer=net)
    x = torch.randn(3, 8)
    velocity = schedule_policy(predict, "0:0.96:1")
    expected = [velocity(x, torch.tensor([t]), None) for t in (1.0, 0.97, 0.9, 0.5)]
    for _ in range(2):  # a second sample switches back to the base weights at its first step
        merged = merged_policy(predict, adapter_weight("0:0.96:1"))
        got = [merged(x, torch.tensor([t]), None) for t in (1.0, 0.97, 0.9, 0.5)]
        for a, b in zip(got, expected):
            assert torch.allclose(a, b, atol=1e-5)
    restore_adapter(net)
    assert torch.equal(net.base_model.model[0].weight, base_weight)
    assert torch.allclose(net(x), expected[-1], atol=1e-6)
