import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


def add_box(ax, text, x, y, w=3.2, h=0.65, fontsize=11):
    """
    添加流程图中的矩形框
    x, y 为矩形左下角坐标
    """
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.03",
        linewidth=1.2,
        edgecolor="black",
        facecolor="white"
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        fontfamily="SimSun"
    )
    return box


def add_arrow(ax, start, end):
    """
    添加箭头
    start 和 end 为箭头起点、终点坐标
    """
    arrow = FancyArrowPatch(
        start,
        end,
        arrowstyle="->",
        mutation_scale=14,
        linewidth=1.2,
        color="black"
    )
    ax.add_patch(arrow)


def draw_flowchart():
    # 设置画布
    fig, ax = plt.subplots(figsize=(8.5, 10))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 13)
    ax.axis("off")

    # =========================
    # 主干分支：FPS-kNN Transformer
    # =========================
    x_main = 1.2
    y0 = 11.6
    gap = 1.15

    add_box(ax, "输入点云", x_main, y0)
    add_box(ax, "FPS 采样中心点", x_main, y0 - gap)
    add_box(ax, "kNN 构造局部 patch", x_main, y0 - 2 * gap)
    add_box(ax, "局部几何特征嵌入", x_main, y0 - 3 * gap)
    add_box(ax, "Transformer 编码器", x_main, y0 - 4 * gap)
    add_box(ax, "Transformer 主分支 logits", x_main, y0 - 5 * gap)

    # 主干箭头
    for i in range(5):
        add_arrow(
            ax,
            (x_main + 1.6, y0 - i * gap),
            (x_main + 1.6, y0 - (i + 1) * gap + 0.65)
        )

    # =========================
    # DGCNN 辅助分支
    # =========================
    x_aux = 5.8
    add_box(ax, "DGCNN 动态图\n辅助分支", x_aux, y0 - 2.2 * gap, w=3.3, h=0.85)
    add_box(ax, "DGCNN 辅助分支 logits", x_aux, y0 - 5 * gap, w=3.3)

    # 从输入点云分出 DGCNN 分支
    add_arrow(
        ax,
        (x_main + 3.2, y0 + 0.33),
        (x_aux, y0 - 2.2 * gap + 0.43)
    )

    # DGCNN 分支内部箭头
    add_arrow(
        ax,
        (x_aux + 1.65, y0 - 2.2 * gap),
        (x_aux + 1.65, y0 - 5 * gap + 0.65)
    )

    # =========================
    # logits 融合与输出
    # =========================
    x_fuse = 3.55
    y_fuse = 3.7

    add_box(ax, "logits 融合\nfinal_logits = transformer_logits + 2.0 × dgcnn_logits",
            x_fuse, y_fuse, w=3.9, h=0.9, fontsize=10)

    add_box(ax, "输出分类结果", x_fuse, y_fuse - 1.4, w=3.9)

    # Transformer logits 指向融合
    add_arrow(
        ax,
        (x_main + 3.2, y0 - 5 * gap + 0.33),
        (x_fuse, y_fuse + 0.45)
    )

    # DGCNN logits 指向融合
    add_arrow(
        ax,
        (x_aux, y0 - 5 * gap + 0.33),
        (x_fuse + 3.9, y_fuse + 0.45)
    )

    # 融合到输出
    add_arrow(
        ax,
        (x_fuse + 1.95, y_fuse),
        (x_fuse + 1.95, y_fuse - 1.4 + 0.65)
    )

    # 图题
    ax.text(
        5,
        0.6,
        "图3.1  改进型 FPS-kNN Transformer 点云分类算法总体流程图",
        ha="center",
        va="center",
        fontsize=11,
        fontfamily="SimSun"
    )

    # 保存图片
    plt.savefig(
        "图3.1_改进型FPS-kNN_Transformer点云分类算法总体流程图.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()


if __name__ == "__main__":
    draw_flowchart()