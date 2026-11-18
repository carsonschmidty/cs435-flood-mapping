import pytest
import torch

from floodmap.models.unet import UNet, masked_bce_dice


@pytest.mark.parametrize("in_channels", [2, 15])
def test_output_matches_input_size(in_channels):
    model = UNet(in_channels=in_channels, base_channels=8)
    for size in (64, 128):
        assert model(torch.randn(2, in_channels, size, size)).shape == (2, 1, size, size)
    with pytest.raises(ValueError):
        model(torch.randn(1, in_channels, 100, 100))


def test_a_full_chip_passes_through():
    model = UNet(base_channels=4).eval()
    with torch.no_grad():
        assert model(torch.randn(1, 2, 512, 512)).shape == (1, 1, 512, 512)


def test_default_model_size():
    def parameters(model):
        return sum(p.numel() for p in model.parameters())

    assert parameters(UNet()) == 7_762_753
    # Thirteen more input bands only widen the first convolution.
    assert parameters(UNet(in_channels=15)) - parameters(UNet()) == 13 * 32 * 9


def test_loss_ignores_invalid_pixels_and_falls_with_better_predictions():
    target = torch.zeros(1, 8, 8)
    target[:, :4] = 1
    valid = torch.ones(1, 8, 8, dtype=torch.bool)
    valid[:, :, 6:] = False

    good = (target * 2 - 1) * 6.0
    bad = -good
    assert masked_bce_dice(good, target, valid) < 0.05 < masked_bce_dice(bad, target, valid)

    # Whatever the model says on invalid pixels must not change the loss.
    scrambled = good.clone()
    scrambled[:, :, 6:] = -scrambled[:, :, 6:]
    assert masked_bce_dice(scrambled, target, valid) == pytest.approx(masked_bce_dice(good, target, valid).item())


def test_can_overfit_one_batch():
    torch.manual_seed(0)
    x = torch.randn(2, 2, 32, 32)
    target = (x[:, 0] > 0).float()  # water wherever the first band is high
    valid = torch.ones_like(target, dtype=torch.bool)
    model = UNet(in_channels=2, base_channels=8, depth=2)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    for _ in range(60):
        loss = masked_bce_dice(model(x)[:, 0], target, valid)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    accuracy = ((model(x)[:, 0] > 0).float() == target).float().mean()
    assert accuracy > 0.95
