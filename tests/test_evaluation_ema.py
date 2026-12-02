import torch

from visual_rl.training.state import EvaluationEMA


def test_evaluation_ema_tracks_polyak_average_and_swaps_back():
    model = torch.nn.Linear(3, 2)
    ema = EvaluationEMA(model, 0.9)
    start = model.weight.detach().clone()
    with torch.no_grad():
        model.weight.add_(1.0)
    assert ema.after_update(1)["art/evaluation_ema_decay"] == 2 / 11
    expected = start * (2 / 11) + (start + 1.0) * (9 / 11)
    with ema.evaluation():
        torch.testing.assert_close(model.weight, expected)
    torch.testing.assert_close(model.weight, start + 1.0)  # live weights restored
    assert ema.after_update(1000)["art/evaluation_ema_decay"] == 0.9
    assert set(ema.stateful()) == {"art_eval_ema"}
