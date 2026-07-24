import torch

from src.model import LSTMClassifier, get_device


def test_forward_pass_shape_cpu():
    model = LSTMClassifier(n_features=29, hidden_size=64, num_layers=1, dropout=0.3)
    x = torch.randn(8, 144, 29)
    logits = model(x)
    assert logits.shape == (8, 3)


def test_forward_pass_shape_multi_layer():
    model = LSTMClassifier(n_features=29, hidden_size=32, num_layers=2, dropout=0.3)
    x = torch.randn(4, 144, 29)
    logits = model(x)
    assert logits.shape == (4, 3)


def test_forward_pass_shape_on_device():
    device = get_device()
    model = LSTMClassifier(n_features=29, hidden_size=64, num_layers=1, dropout=0.3).to(device)
    x = torch.randn(8, 144, 29).to(device)
    logits = model(x)
    assert logits.shape == (8, 3)
    assert logits.device.type == device.type


def test_logits_are_not_softmaxed():
    # raw logits should NOT sum to 1 across classes (a softmaxed output would, roughly)
    model = LSTMClassifier(n_features=5, hidden_size=8, num_layers=1, dropout=0.0)
    x = torch.randn(16, 10, 5)
    logits = model(x)
    row_sums = logits.sum(dim=-1)
    assert not torch.allclose(row_sums, torch.ones(16), atol=1e-3)
