"""Validation datasets reuse the training split's action normalization stats.

The model is trained on actions normalized with the train split's mean / std, so the
val split must normalize with the same stats, also when train and val come from
separate paths (as in the PushT config) or file lists.
"""

import pickle
import sys
import types
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def _write_pusht_split(directory, num_trajectories, length, mean, std, seed):
    directory.mkdir(parents=True)
    generator = torch.Generator().manual_seed(seed)
    torch.save(torch.zeros(num_trajectories, length, 5), directory / "states.pth")
    torch.save(mean + std * torch.randn(num_trajectories, length, 2, generator=generator), directory / "rel_actions.pth")
    with open(directory / "seq_lengths.pkl", "wb") as f:
        pickle.dump([length] * num_trajectories, f)


def test_separate_path_val_split_reuses_train_action_stats(tmp_path, monkeypatch):
    # Videos are never decoded here; stand in for the optional decord dependency.
    decord = types.SimpleNamespace(bridge=types.SimpleNamespace(set_bridge=lambda *args: None), VideoReader=None)
    monkeypatch.setitem(sys.modules, "decord", decord)
    from wm_datasets import create_train_val_datasets

    # A val split whose action distribution differs from train's, as any finite split can.
    _write_pusht_split(tmp_path / "train", 40, 30, torch.tensor([0.0, 0.0]), torch.tensor([10.0, 10.0]), 0)
    _write_pusht_split(tmp_path / "val", 10, 30, torch.tensor([5.0, -5.0]), torch.tensor([20.0, 20.0]), 1)

    train, val = create_train_val_datasets(
        dataset_name="pusht",
        data_path_train=str(tmp_path / "train"),
        data_path_val=str(tmp_path / "val"),
        num_frames=4,
        frame_interval=5,
        normalize_action=True,
        use_relative_actions=True,
        action_scale=100.0,
    )

    assert torch.equal(val._raw_action_mean, train._raw_action_mean)
    assert torch.equal(val._raw_action_std, train._raw_action_std)
