import numpy as np
import torch

from experiments.duet.separate import CROP, SR, Splitter, separate, training_loss
from scripts.duet_train import remix


def test_source_masks_are_complementary():
    torch.set_num_threads(2)
    torch.manual_seed(101)
    model = Splitter()
    x = np.random.default_rng(42).standard_normal(SR + 171).astype("float32")
    piano, violin = separate(model, x)
    np.testing.assert_allclose(piano + violin, x, atol=5e-7)
    assert np.isfinite(violin).all()


def test_training_draws_and_gradients():
    torch.set_num_threads(2)
    torch.manual_seed(13)
    bank = torch.randn(2, CROP * 5)
    sizes = np.array([CROP * 2, CROP * 3])
    batch = remix(bank, sizes, 2, np.random.default_rng(17))
    assert batch.shape == (2, 2, CROP)
    assert (batch[-1].abs().sum(1) == 0).sum() == 1
    model = Splitter()
    error = training_loss(model, batch)
    error.backward()
    assert torch.isfinite(error)
    assert torch.isfinite(model.head.weight.grad).all()
