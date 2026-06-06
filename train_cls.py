import os
import time
import copy
from datetime import datetime
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler
import matplotlib.pyplot as plt
from tqdm import tqdm

import config
from utils.dataset_modelnet import ModelNet40Dataset
from models.model_cls import PointCloudClassifier


class TrainLogger:
    """Write training summaries to both terminal and a timestamped log file."""

    def __init__(self):
        os.makedirs(config.LOG_DIR, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.path = os.path.join(config.LOG_DIR, f"train_{timestamp}.log")
        self.file = open(self.path, "a", encoding="utf-8", buffering=1)

    def log(self, message=""):
        print(message)
        self.file.write(str(message) + "\n")

    def close(self):
        self.file.close()


class ModelEma:
    """维护模型参数的指数滑动平均，用于更稳定的验证和保存。"""

    def __init__(self, model, decay: float):
        self.module = copy.deepcopy(model).eval()
        self.decay = decay
        for param in self.module.parameters():
            param.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        model_state = model.state_dict()
        ema_state = self.module.state_dict()

        for name, ema_value in ema_state.items():
            model_value = model_state[name].detach()
            if ema_value.dtype.is_floating_point:
                ema_value.mul_(self.decay).add_(model_value, alpha=1.0 - self.decay)
            else:
                ema_value.copy_(model_value)

    def load_state_dict(self, state_dict):
        self.module.load_state_dict(state_dict)


class FocalLoss(nn.Module):
    """Cross entropy with focal reweighting for hard examples."""

    def __init__(self, gamma: float, label_smoothing: float = 0.0, weight=None):
        super().__init__()
        self.gamma = gamma
        self.ce = nn.CrossEntropyLoss(
            weight=weight,
            label_smoothing=label_smoothing,
            reduction="none"
        )

    def forward(self, logits, labels):
        ce_loss = self.ce(logits, labels)
        pt = torch.exp(-ce_loss).clamp(min=1e-6, max=1.0)
        focal_weight = (1.0 - pt) ** self.gamma
        return (focal_weight * ce_loss).mean()


def build_class_weights(class_to_idx, device):
    class_weights = getattr(config, "HARD_CLASS_LOSS_WEIGHTS", {})
    if not class_weights:
        return None

    weights = torch.ones(config.NUM_CLASSES, dtype=torch.float32, device=device)
    for class_name, weight in class_weights.items():
        if class_name in class_to_idx:
            weights[class_to_idx[class_name]] = float(weight)
    return weights


def build_hard_class_sampler(dataset):
    class_sample_weights = getattr(config, "HARD_CLASS_SAMPLE_WEIGHTS", {})
    if not getattr(config, "USE_HARD_CLASS_SAMPLER", False) or not class_sample_weights:
        return None

    idx_to_class = {idx: name for name, idx in dataset.class_to_idx.items()}
    sample_weights = []
    for label in dataset.labels:
        class_name = idx_to_class[label]
        sample_weights.append(float(class_sample_weights.get(class_name, 1.0)))

    return WeightedRandomSampler(
        weights=torch.DoubleTensor(sample_weights),
        num_samples=len(sample_weights),
        replacement=True
    )


def extract_model_state(state):
    """兼容普通 state_dict、checkpoint 和 EMA checkpoint。"""
    if isinstance(state, dict):
        if "ema_model" in state:
            return state["ema_model"]
        if "model" in state:
            return state["model"]
    return state


def load_state_flexible(model, state_dict):
    """Load matching parameters and skip new or shape-mismatched layers."""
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

    return len(matched_state), len(model_state)


def evaluate(model, loader, device):
    """单次测试集评估。"""
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for points, labels in loader:
            points = points.to(device)
            labels = labels.to(device)

            logits = model(points)
            preds = torch.argmax(logits, dim=1)

            correct += (preds == labels).sum().item()
            total += labels.size(0)

    return correct / total if total > 0 else 0.0


def build_optimizer(model):
    aux_params = []
    base_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if (
            name.startswith("edge_aux")
            or name == "edge_logit_scale"
            or name.startswith("dgcnn_aux")
            or name == "dgcnn_logit_scale"
        ):
            aux_params.append(param)
        else:
            base_params.append(param)

    param_groups = [
        {
            "params": base_params,
            "lr": config.LEARNING_RATE,
            "weight_decay": config.WEIGHT_DECAY
        }
    ]

    if aux_params:
        param_groups.append(
            {
                "params": aux_params,
                "lr": getattr(
                    config,
                    "DGCNN_LEARNING_RATE",
                    getattr(config, "EDGE_LEARNING_RATE", config.LEARNING_RATE)
                ),
                "weight_decay": config.WEIGHT_DECAY
            }
        )

    return torch.optim.AdamW(param_groups)


def freeze_base_for_dgcnn_aux(model):
    if not (
        getattr(config, "USE_DGCNN_AUX", False)
        and getattr(config, "FREEZE_BASE_FOR_DGCNN_AUX", False)
    ):
        return

    for name, param in model.named_parameters():
        trainable = name.startswith("dgcnn_aux") or name == "dgcnn_logit_scale"
        param.requires_grad_(trainable)


def keep_frozen_base_eval(model):
    if not (
        getattr(config, "USE_DGCNN_AUX", False)
        and getattr(config, "FREEZE_BASE_FOR_DGCNN_AUX", False)
    ):
        return

    model.backbone.eval()
    model.head.eval()
    if hasattr(model, "attention_pool"):
        model.attention_pool.eval()
    if hasattr(model, "edge_aux"):
        model.edge_aux.eval()


def plot_curves(loss_list, acc_list):
    """保存训练曲线。"""
    epochs = range(1, len(loss_list) + 1)

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, loss_list, marker="o")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training Loss Curve")
    plt.grid(True)
    plt.savefig(config.LOSS_CURVE_PATH)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, acc_list, marker="o")
    plt.xlabel("Epoch")
    plt.ylabel("Test Accuracy")
    plt.title("Test Accuracy Curve")
    plt.grid(True)
    plt.savefig(config.ACC_CURVE_PATH)
    plt.close()


def save_checkpoint(epoch, model, optimizer, scheduler, best_test_acc, ema=None):
    """保存完整 checkpoint。"""
    checkpoint = {
        "epoch": epoch,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "best_test_acc": best_test_acc
    }
    if ema is not None:
        checkpoint["ema_model"] = ema.module.state_dict()
    torch.save(checkpoint, config.CHECKPOINT_PATH)

def load_checkpoint(model, optimizer, scheduler, device, ema=None, logger=None):
    """从 best 模型加载参数，不加载坏掉的 checkpoint 优化器状态。"""
    log = logger.log if logger is not None else print
    load_path = config.SAVE_MODEL_PATH
    if not os.path.exists(load_path):
        load_path = getattr(config, "PRETRAINED_MODEL_PATH", "")

    if not load_path or not os.path.exists(load_path):
        log("[WARNING] No model found. Training from scratch.")
        return 0, 0.0

    state = torch.load(load_path, map_location=device)

    model_state = extract_model_state(state)
    if load_path == config.SAVE_MODEL_PATH:
        try:
            model.load_state_dict(model_state)
            loaded_msg = "Loaded full checkpoint"
        except RuntimeError:
            matched, total = load_state_flexible(model, model_state)
            loaded_msg = f"Loaded compatible checkpoint tensors ({matched}/{total} tensors matched)"
    else:
        matched, total = load_state_flexible(model, model_state)
        loaded_msg = f"Loaded warm-start weights ({matched}/{total} tensors matched)"

    if ema is not None:
        ema.load_state_dict(model.state_dict())

    log(f"[INFO] {loaded_msg}: {load_path}")
    log("[INFO] Optimizer and scheduler are reinitialized.")
    log(f"[INFO] Initial learning rate: {config.LEARNING_RATE}")

    return 0, 0.0

def train():
    """最终版训练函数，支持在已有 checkpoint 基础上继续训练指定轮数。"""
    logger = TrainLogger()
    log = logger.log

    device = torch.device(config.DEVICE if torch.cuda.is_available() else "cpu")
    log("=" * 80)
    log(f"Training log: {logger.path}")
    log(f"Start time   : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    log(f"Device       : {device}")
    if device.type == "cuda":
        log(f"GPU          : {torch.cuda.get_device_name(0)}")
    log(
        "Config       : "
        f"num_points={config.NUM_POINTS}, batch_size={config.BATCH_SIZE}, "
        f"input_dim={getattr(config, 'INPUT_DIM', 3)}, "
        f"use_normals={getattr(config, 'USE_NORMALS', False)}, "
        f"augment={getattr(config, 'USE_AUGMENT', False)}, "
        f"aug_rotate_z={getattr(config, 'AUG_ROTATE_Z', True)}, "
        f"aug_scale={getattr(config, 'AUG_SCALE', True)}, "
        f"aug_shift={getattr(config, 'AUG_SHIFT', True)}, "
        f"aug_jitter={getattr(config, 'AUG_JITTER', True)}, "
        f"aug_dropout={getattr(config, 'AUG_POINT_DROPOUT', True)}, "
        f"extra_epochs={config.EXTRA_EPOCHS}, "
        f"lr={config.LEARNING_RATE}, min_lr={config.MIN_LR}, "
        f"weight_decay={config.WEIGHT_DECAY}, label_smoothing={config.LABEL_SMOOTHING}, "
        f"dropout={config.DROPOUT}, knn_k={config.KNN_K}, "
        f"num_groups={config.NUM_GROUPS}, group_size={config.GROUP_SIZE}, "
        f"multi_scale_extra={getattr(config, 'MULTISCALE_EXTRA_GROUP_SIZES', [])}, "
        f"hierarchical={getattr(config, 'USE_HIERARCHICAL_PATCHES', False)}, "
        f"second_groups={getattr(config, 'SECOND_NUM_GROUPS', None)}, "
        f"second_group_size={getattr(config, 'SECOND_GROUP_SIZE', None)}, "
        f"geometry_stats={getattr(config, 'USE_GEOMETRY_STATS', False)}, "
        f"covariance_stats={getattr(config, 'USE_COVARIANCE_STATS', False)}, "
        f"attention_pooling={getattr(config, 'USE_ATTENTION_POOLING', False)}, "
        f"edge_aux={getattr(config, 'USE_EDGE_AUX', False)}, "
        f"edge_lr={getattr(config, 'EDGE_LEARNING_RATE', None)}, "
        f"edge_aux_weight={getattr(config, 'EDGE_AUX_LOSS_WEIGHT', None)}, "
        f"dgcnn_aux={getattr(config, 'USE_DGCNN_AUX', False)}, "
        f"dgcnn_lr={getattr(config, 'DGCNN_LEARNING_RATE', None)}, "
        f"dgcnn_aux_weight={getattr(config, 'DGCNN_AUX_LOSS_WEIGHT', None)}, "
        f"dgcnn_fusion_override={getattr(config, 'DGCNN_FUSION_SCALE_OVERRIDE', None)}, "
        f"freeze_base_for_dgcnn={getattr(config, 'FREEZE_BASE_FOR_DGCNN_AUX', False)}, "
        f"focal_loss={getattr(config, 'USE_FOCAL_LOSS', False)}, "
        f"focal_gamma={getattr(config, 'FOCAL_GAMMA', None)}, "
        f"hard_class_weights={bool(getattr(config, 'HARD_CLASS_LOSS_WEIGHTS', {}))}, "
        f"hard_class_sampler={getattr(config, 'USE_HARD_CLASS_SAMPLER', False)}, "
        f"amp={config.USE_AMP}, ema={config.USE_EMA}"
    )
    log("=" * 80)

    train_dataset = ModelNet40Dataset(split="train", random_sample=True)
    test_dataset = ModelNet40Dataset(split="test", random_sample=False)

    log(f"Train dataset size: {len(train_dataset)}")
    log(f"Test dataset size : {len(test_dataset)}")

    train_sampler = build_hard_class_sampler(train_dataset)
    if train_sampler is not None:
        log(f"Hard class sampler: {getattr(config, 'HARD_CLASS_SAMPLE_WEIGHTS', {})}")

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=0
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    model = PointCloudClassifier().to(device)
    freeze_base_for_dgcnn_aux(model)

    class_weights = build_class_weights(train_dataset.class_to_idx, device)
    if class_weights is not None:
        log(f"Class weights : {getattr(config, 'HARD_CLASS_LOSS_WEIGHTS', {})}")

    if getattr(config, "USE_FOCAL_LOSS", False):
        criterion = FocalLoss(
            gamma=getattr(config, "FOCAL_GAMMA", 1.5),
            label_smoothing=config.LABEL_SMOOTHING,
            weight=class_weights
        )
    else:
        criterion = nn.CrossEntropyLoss(
            label_smoothing=config.LABEL_SMOOTHING,
            weight=class_weights
        )

    optimizer = build_optimizer(model)

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=config.EXTRA_EPOCHS,
        eta_min=config.MIN_LR
    )

    scaler = torch.cuda.amp.GradScaler(
        enabled=(config.USE_AMP and device.type == "cuda")
    )

    ema = ModelEma(model, config.EMA_DECAY) if config.USE_EMA else None

    start_epoch = 0
    best_test_acc = 0.0

    if config.RESUME:
        start_epoch, _ = load_checkpoint(model, optimizer, scheduler, device, ema=ema, logger=logger)
        eval_model = ema.module if ema is not None else model
        best_test_acc = evaluate(eval_model, test_loader, device)
        log(f"[INFO] Test accuracy after loading best model: {best_test_acc:.4f}")
        if not os.path.exists(config.SAVE_MODEL_PATH):
            torch.save(eval_model.state_dict(), config.SAVE_MODEL_PATH)
            log(f"[INFO] Seeded best model path from loaded weights: {config.SAVE_MODEL_PATH}")

    # 关键：继续训练 EXTRA_EPOCHS 轮
    end_epoch = start_epoch + config.EXTRA_EPOCHS

    loss_list = []
    test_acc_list = []

    log(f"Best model path : {config.SAVE_MODEL_PATH}")
    log(f"Last model path : {config.LAST_MODEL_PATH}")
    log(f"Checkpoint path : {config.CHECKPOINT_PATH}")
    log(f"Training epochs : {start_epoch + 1} to {end_epoch}")

    for epoch in range(start_epoch, end_epoch):
        model.train()
        keep_frozen_base_eval(model)

        epoch_start_time = time.time()
        total_loss = 0.0
        train_correct = 0
        train_total = 0

        pbar = tqdm(
            train_loader,
            desc=f"Epoch {epoch + 1}/{end_epoch}",
            ncols=100
        )

        for points, labels in pbar:
            points = points.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            with torch.cuda.amp.autocast(
                enabled=(config.USE_AMP and device.type == "cuda")
            ):
                logits = model(points)
                loss = criterion(logits, labels)
                aux_logits = getattr(model, "last_aux_logits", None)
                if getattr(config, "USE_EDGE_AUX", False) and aux_logits is not None:
                    aux_loss = criterion(aux_logits, labels)
                    loss = loss + getattr(config, "EDGE_AUX_LOSS_WEIGHT", 0.3) * aux_loss
                dgcnn_logits = getattr(model, "last_dgcnn_logits", None)
                if getattr(config, "USE_DGCNN_AUX", False) and dgcnn_logits is not None:
                    dgcnn_loss = criterion(dgcnn_logits, labels)
                    loss = loss + getattr(config, "DGCNN_AUX_LOSS_WEIGHT", 0.8) * dgcnn_loss

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=config.GRAD_CLIP_NORM
            )
            scaler.step(optimizer)
            scaler.update()
            if ema is not None:
                ema.update(model)

            total_loss += loss.item()

            preds = torch.argmax(logits.detach(), dim=1)
            train_correct += (preds == labels).sum().item()
            train_total += labels.size(0)

            current_train_acc = train_correct / train_total if train_total > 0 else 0.0

            pbar.set_postfix({
                "loss": f"{loss.item():.4f}",
                "acc": f"{current_train_acc:.4f}"
            })

        avg_loss = total_loss / len(train_loader)
        train_acc = train_correct / train_total if train_total > 0 else 0.0

        eval_model = ema.module if ema is not None else model
        test_acc = evaluate(eval_model, test_loader, device)

        loss_list.append(avg_loss)
        test_acc_list.append(test_acc)

        torch.save(model.state_dict(), config.LAST_MODEL_PATH)

        updated = False
        if test_acc > best_test_acc:
            best_test_acc = test_acc
            torch.save(eval_model.state_dict(), config.SAVE_MODEL_PATH)
            updated = True

        scheduler.step()
        save_checkpoint(epoch + 1, model, optimizer, scheduler, best_test_acc, ema=ema)

        current_lr = scheduler.get_last_lr()[0]
        epoch_time = time.time() - epoch_start_time

        log("=" * 60)
        log(f"Epoch {epoch + 1}/{end_epoch} Summary")
        log(f"Train Loss   : {avg_loss:.4f}")
        log(f"Train Acc    : {train_acc:.4f}")
        log(f"Test Acc     : {test_acc:.4f}")
        log(f"Best Test Acc: {best_test_acc:.4f}")
        log(f"Learning Rate: {current_lr:.6f}")
        log(f"Eval Model   : {'EMA' if ema is not None else 'Raw'}")
        if getattr(config, "USE_EDGE_AUX", False):
            edge_scale = getattr(eval_model, "edge_logit_scale", None)
            if edge_scale is not None:
                log(f"Edge Scale   : {edge_scale.detach().item():.6f}")
        if getattr(config, "USE_DGCNN_AUX", False):
            dgcnn_scale = getattr(eval_model, "dgcnn_logit_scale", None)
            if dgcnn_scale is not None:
                log(f"DGCNN Scale  : {dgcnn_scale.detach().item():.6f}")
        log(f"Epoch Time   : {epoch_time:.2f} s")
        log(f"Last Model   : {config.LAST_MODEL_PATH}")
        log(f"Best Model   : {config.SAVE_MODEL_PATH}")
        log(
            "CSV,"
            f"epoch={epoch + 1},"
            f"train_loss={avg_loss:.6f},"
            f"train_acc={train_acc:.6f},"
            f"test_acc={test_acc:.6f},"
            f"best_test_acc={best_test_acc:.6f},"
            f"lr={current_lr:.8f},"
            f"epoch_time={epoch_time:.2f},"
            f"updated={int(updated)}"
        )

        if updated:
            log("[INFO] Best model updated and saved.")

        if best_test_acc >= 0.90:
            log("[INFO] Current model has reached 90%+ test accuracy.")

        log("=" * 60)

    plot_curves(loss_list, test_acc_list)

    log("Training finished.")
    log(f"Best test accuracy: {best_test_acc:.6f}")
    log(f"Best model saved to: {config.SAVE_MODEL_PATH}")
    log(f"Last model saved to: {config.LAST_MODEL_PATH}")
    log(f"End time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    log(f"Log file: {logger.path}")
    logger.close()


if __name__ == "__main__":
    train()
