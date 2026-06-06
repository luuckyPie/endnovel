import os
import math
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

import config
from utils.dataset_modelnet import ModelNet40Dataset
from models.model_cls import PointCloudClassifier
from models.fps_single_model_cls import SingleScaleFPSPointCloudClassifier
from models.legacy_model_cls import LegacyPointCloudClassifier


def load_model_weights(model, path, device):
    """兼容普通 state_dict、checkpoint 和 EMA checkpoint 格式。"""
    state = torch.load(path, map_location=device)

    if isinstance(state, dict) and "ema_model" in state:
        model.load_state_dict(state["ema_model"])
    elif isinstance(state, dict) and "model" in state:
        model.load_state_dict(state["model"])
    else:
        model.load_state_dict(state)


def load_model_weights_flexible(model, path, device):
    state = torch.load(path, map_location=device)

    if isinstance(state, dict) and "ema_model" in state:
        state_dict = state["ema_model"]
    elif isinstance(state, dict) and "model" in state:
        state_dict = state["model"]
    else:
        state_dict = state

    try:
        model.load_state_dict(state_dict)
    except RuntimeError:
        model_state = model.state_dict()
        matched_state = {}
        for name, value in state_dict.items():
            if name in model_state and model_state[name].shape == value.shape:
                matched_state[name] = value
            elif (
                name == "backbone.embedding.0.weight"
                and name in model_state
                and value.ndim == 2
                and model_state[name].ndim == 2
                and value.shape[0] == model_state[name].shape[0]
                and value.shape[1] < model_state[name].shape[1]
            ):
                expanded = model_state[name].clone()
                expanded[:, :value.shape[1]] = value
                expanded[:, value.shape[1]:] = 0.0
                matched_state[name] = expanded
        model_state.update(matched_state)
        model.load_state_dict(model_state)
        print(f"[WARNING] Partially loaded weights: {len(matched_state)}/{len(model_state)} tensors")


def rotate_z_torch(points, angle: float):
    """绕 z 轴旋转一批点云，用于测试时增强。"""
    cos_theta = math.cos(angle)
    sin_theta = math.sin(angle)

    rot = points.new_tensor([
        [cos_theta, -sin_theta, 0.0],
        [sin_theta, cos_theta, 0.0],
        [0.0, 0.0, 1.0]
    ])

    return points @ rot.T


def forward_tta(model, points):
    """Average logits over lightweight test-time scale augmentations."""
    if not config.TEST_TTA_SCALE:
        return model(points)

    logits = None
    for scale in config.TEST_TTA_SCALE_VALUES:
        scaled_points = points * scale
        current_logits = model(scaled_points)
        logits = current_logits if logits is None else logits + current_logits

    return logits / len(config.TEST_TTA_SCALE_VALUES)


def test_single(model, loader, device):
    """单次测试。"""
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for points, labels in tqdm(loader, desc="Single Test", ncols=100):
            points = points.to(device)
            labels = labels.to(device)

            logits = forward_tta(model, points)
            preds = torch.argmax(logits, dim=1)

            correct += (preds == labels).sum().item()
            total += labels.size(0)

    return correct / total if total > 0 else 0.0


def test_vote(model, device, vote_num: int = 10):
    """投票测试，多次随机采样同一测试集并平均 logits。"""
    model.eval()

    logits_sum = None
    labels_all = None

    for vote in range(vote_num):
        test_dataset = ModelNet40Dataset(
            split="test",
            random_sample=True
        )

        test_loader = DataLoader(
            test_dataset,
            batch_size=config.BATCH_SIZE,
            shuffle=False,
            num_workers=0
        )

        all_logits = []
        all_labels = []

        with torch.no_grad():
            for points, labels in tqdm(
                test_loader,
                desc=f"Vote {vote + 1}/{vote_num}",
                ncols=100
            ):
                points = points.to(device)
                if config.TEST_TTA_ROTATE_Z:
                    angle = 2.0 * math.pi * vote / vote_num
                    points = rotate_z_torch(points, angle)
                logits = forward_tta(model, points)

                all_logits.append(logits.cpu())
                all_labels.append(labels)

        vote_logits = torch.cat(all_logits, dim=0)
        vote_labels = torch.cat(all_labels, dim=0)

        if logits_sum is None:
            logits_sum = vote_logits
            labels_all = vote_labels
        else:
            logits_sum += vote_logits

    avg_logits = logits_sum / vote_num
    preds = torch.argmax(avg_logits, dim=1)

    correct = (preds == labels_all).sum().item()
    total = labels_all.size(0)

    return correct / total if total > 0 else 0.0


def build_model(path, device, model_type="fps"):
    if model_type == "legacy":
        model = LegacyPointCloudClassifier().to(device)
    elif model_type == "fps_single":
        model = SingleScaleFPSPointCloudClassifier().to(device)
    else:
        model = PointCloudClassifier().to(device)
    load_model_weights_flexible(model, path, device)
    model.eval()
    return model


def test_single_ensemble(models, loader, device):
    for model in models:
        model.eval()

    correct = 0
    total = 0

    with torch.no_grad():
        for points, labels in tqdm(loader, desc="Single Ensemble Test", ncols=100):
            points = points.to(device)
            labels = labels.to(device)

            logits = torch.stack([forward_tta(model, points) for model in models], dim=0).mean(dim=0)
            preds = torch.argmax(logits, dim=1)

            correct += (preds == labels).sum().item()
            total += labels.size(0)

    return correct / total if total > 0 else 0.0


def test_vote_ensemble(models, device, vote_num: int = 10):
    for model in models:
        model.eval()

    logits_sum = None
    labels_all = None

    for vote in range(vote_num):
        test_dataset = ModelNet40Dataset(
            split="test",
            random_sample=True
        )

        test_loader = DataLoader(
            test_dataset,
            batch_size=config.BATCH_SIZE,
            shuffle=False,
            num_workers=0
        )

        all_logits = []
        all_labels = []

        with torch.no_grad():
            for points, labels in tqdm(
                test_loader,
                desc=f"Ensemble Vote {vote + 1}/{vote_num}",
                ncols=100
            ):
                points = points.to(device)
                if config.TEST_TTA_ROTATE_Z:
                    angle = 2.0 * math.pi * vote / vote_num
                    points = rotate_z_torch(points, angle)

                logits = torch.stack([forward_tta(model, points) for model in models], dim=0).mean(dim=0)
                all_logits.append(logits.cpu())
                all_labels.append(labels)

        vote_logits = torch.cat(all_logits, dim=0)
        vote_labels = torch.cat(all_labels, dim=0)

        if logits_sum is None:
            logits_sum = vote_logits
            labels_all = vote_labels
        else:
            logits_sum += vote_logits

    avg_logits = logits_sum / vote_num
    preds = torch.argmax(avg_logits, dim=1)

    correct = (preds == labels_all).sum().item()
    total = labels_all.size(0)

    return correct / total if total > 0 else 0.0


def test():
    """最终测试函数。"""
    device = torch.device(config.DEVICE if torch.cuda.is_available() else "cpu")
    print("当前设备:", device)

    test_dataset = ModelNet40Dataset(
        split="test",
        random_sample=False
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    if config.USE_ENSEMBLE_TEST:
        model_types = getattr(config, "ENSEMBLE_MODEL_TYPES", ["fps"] * len(config.ENSEMBLE_MODEL_PATHS))
        models = [
            build_model(path, device, model_type=model_type)
            for path, model_type in zip(config.ENSEMBLE_MODEL_PATHS, model_types)
        ]
        print("Ensemble Models:")
        for path, model_type in zip(config.ENSEMBLE_MODEL_PATHS, model_types):
            print(f" - [{model_type}] {path}")

        single_acc = test_single_ensemble(models, test_loader, device)
        print(f"Single Ensemble Test Accuracy: {single_acc:.4f}")

        if getattr(config, "RUN_VOTE_TEST", True):
            vote_acc = test_vote_ensemble(models, device, vote_num=config.VOTE_NUM)
            print(f"Vote Ensemble Test Accuracy ({config.VOTE_NUM} votes): {vote_acc:.4f}")
    else:
        model_path = config.SAVE_MODEL_PATH
        model_type = "fps"
        if not os.path.exists(model_path):
            model_path = config.PRETRAINED_MODEL_PATH
            model_type = getattr(config, "PRETRAINED_MODEL_TYPE", "fps")
            print(f"[WARNING] Best model not found, using pretrained model: {model_path}")

        model = build_model(model_path, device, model_type=model_type)
        print(f"Model: {model_path}")

        single_acc = test_single(model, test_loader, device)
        print(f"Single Test Accuracy: {single_acc:.4f}")

        if getattr(config, "RUN_VOTE_TEST", True):
            vote_acc = test_vote(model, device, vote_num=config.VOTE_NUM)
            print(f"Vote Test Accuracy ({config.VOTE_NUM} votes): {vote_acc:.4f}")


if __name__ == "__main__":
    test()
