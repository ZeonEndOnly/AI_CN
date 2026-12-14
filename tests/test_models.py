import torch

from src.cipher_model import build_cipher_model


def _graph(B):
    return (
        torch.zeros(B, 8),
        torch.zeros(2, 0, dtype=torch.long),
        torch.zeros(0, 8),
        torch.arange(B),
    )


def test_forward_shapes_and_loss():
    torch.manual_seed(0)
    model = build_cipher_model(device=torch.device("cpu"), num_features=36)
    x = torch.randn(4, 36)
    recon, mask, loss = model.pretrain_forward(x)
    assert recon.shape == (4, 36) and mask.shape == (4, 36) and torch.isfinite(loss)
    out = model(x, *_graph(4), return_embeddings=True)
    assert out["logits"].shape == (4, 15)
    assert out["anomaly_score"].shape == (4,)
    total, metrics = model.compute_loss(out, torch.tensor([0, 1, 2, 3]))
    total.backward()
    assert set(metrics) == {"loss_total", "loss_ce", "loss_recon"}


def test_predict_returns_probabilities():
    model = build_cipher_model(device=torch.device("cpu"))
    preds = model.predict(torch.randn(3, 41), *_graph(3))
    assert torch.allclose(preds["probs"].sum(-1), torch.ones(3), atol=1e-5)


def test_masked_reconstruction_error_is_deterministic():
    import torch
    from src.config import SST_CONFIG
    from src.models import SSTTransformer

    cfg = dict(SST_CONFIG, num_features=10, d_model=16, nhead=2, num_encoder_layers=1, dim_feedforward=32)
    torch.manual_seed(0)
    m = SSTTransformer(cfg)
    x = torch.randn(8, 10)
    a = m.masked_reconstruction_error(x)
    b = m.masked_reconstruction_error(x)
    assert a.shape == (8,)
    assert torch.allclose(a, b)
