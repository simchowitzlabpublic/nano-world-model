"""Min-SNR-gamma loss weighting in GaussianDiffusion.training_losses.

Min-SNR-gamma (Hang et al., ICCV 2023) weights the x_0 error by min(SNR, gamma), so the
same x_0 error must give the same loss whichever target the model predicts, and under
diffusion forcing each frame's error must be weighted by that frame's own SNR.
"""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from diffusion import create_diffusion  # noqa: E402
import diffusion.gaussian_diffusion as gd  # noqa: E402

GAMMA = 5.0


def _diffusion(pred_name):
    return create_diffusion(
        timestep_respacing="",
        noise_schedule="squaredcos_cap_v2",
        pred_name=pred_name,
        diffusion_steps=1000,
        snr_gamma=GAMMA,
        zero_terminal_snr=False,
    )


@pytest.mark.parametrize("timestep", [100, 400, 700, 950])
def test_same_x0_error_same_loss_for_every_target(timestep):
    torch.manual_seed(0)
    x0 = torch.randn(1, 2, 4, 4, 4)
    noise = torch.randn_like(x0)
    x0_error = 0.1 * torch.randn_like(x0)
    t = torch.full((1,), timestep, dtype=torch.long)

    losses = []
    for pred_name in ("x", "eps", "v"):
        diffusion = _diffusion(pred_name)
        alpha_bar = gd._extract_into_tensor_2d(diffusion.alphas_cumprod, t, x0.shape)
        x_t = diffusion.q_sample(x0, t, noise=noise)
        x0_hat = x0 + x0_error
        eps_hat = (x_t - alpha_bar.sqrt() * x0_hat) / (1 - alpha_bar).sqrt()
        output = {"x": x0_hat, "eps": eps_hat, "v": alpha_bar.sqrt() * eps_hat - (1 - alpha_bar).sqrt() * x0_hat}[pred_name]
        losses.append(diffusion.training_losses(lambda *args, **kwargs: output, x0, t, noise=noise)["loss"].item())

    alpha_bar = float(_diffusion("x").alphas_cumprod[timestep])
    snr = alpha_bar / (1 - alpha_bar)
    expected = min(snr, GAMMA) * (x0_error**2).mean().item()
    assert losses == pytest.approx([expected] * 3, rel=1e-4)


def test_diffusion_forcing_weights_each_frame_by_its_snr():
    torch.manual_seed(0)
    diffusion = _diffusion("eps")
    x0 = torch.randn(1, 2, 4, 4, 4)
    noise = torch.randn_like(x0)
    t = torch.tensor([[50, 950]])  # a nearly clean and a nearly pure-noise frame

    def loss_with_unit_error_on(frame):
        eps_hat = noise.clone()
        eps_hat[:, frame] += 1.0
        return diffusion.training_losses(lambda *args, **kwargs: eps_hat, x0, t, noise=noise)["loss"].item()

    alpha_bar = torch.tensor([diffusion.alphas_cumprod[50], diffusion.alphas_cumprod[950]])
    snr = alpha_bar / (1 - alpha_bar)
    weight = torch.clamp(snr, max=GAMMA) / snr
    assert loss_with_unit_error_on(0) == pytest.approx(weight[0].item() / 2, rel=1e-4)
    assert loss_with_unit_error_on(1) == pytest.approx(weight[1].item() / 2, rel=1e-4)
