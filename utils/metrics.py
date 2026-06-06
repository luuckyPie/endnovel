import torch


def accuracy(preds: torch.Tensor, labels: torch.Tensor) -> float:
    """计算分类准确率。"""
    pred_cls = torch.argmax(preds, dim=1)
    correct = (pred_cls == labels).sum().item()
    total = labels.size(0)
    return correct / total