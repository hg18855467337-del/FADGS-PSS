import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE


def plot_features_subplot(ax, old_xy, new_xy, label_text, xlim, ylim):
    # 先绘制增强点，再绘制初始点，避免初始点被遮挡
    if new_xy is not None:
        ax.scatter(
            new_xy[:, 0], new_xy[:, 1],
            color="#1f77b4", alpha=0.6, s=80,
            edgecolors="none", zorder=1,
            label="Augmented-feature vectors",
        )

    ax.scatter(
        old_xy[:, 0], old_xy[:, 1],
        color="#d62728", alpha=0.9, s=150,
        edgecolors="black", linewidths=1, zorder=3,
        label="Initial-feature vectors",
    )

    ax.text(
        0.5, -0.15, label_text, transform=ax.transAxes,
        fontsize=14, fontweight="bold", ha="center", va="center",
    )

    # 所有子图使用相同的坐标范围与比例
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_aspect("equal", adjustable="box")
    ax.tick_params(
        axis="both", which="major", labelsize=10,
        labelbottom=True, labelleft=True,
    )
    ax.grid(False)


def create_visualization(
    data_old, data_new_1, data_new_2, data_new_3,
    output_path="four_subplots_visualization.png",
):
    # 1.npy 仅放入一次，四组数据共同降维
    data_groups = [data_old, data_new_1, data_new_2, data_new_3]
    data_all = np.concatenate(data_groups, axis=0)
    print(f"Joint t-SNE input shape: {data_all.shape}")

    xy_all = TSNE(
        n_components=3,
        perplexity=5,
        init="pca",
        learning_rate="auto",
        random_state=42,
    ).fit_transform(data_all)

    # 按各组样本数拆分降维结果
    split_indices = np.cumsum([len(group) for group in data_groups])[:-1]
    old_xy, new_xy_1, new_xy_2, new_xy_3 = np.split(
        xy_all, split_indices, axis=0,
    )

    # 根据全部点计算统一边界，四个子图均保留 15% 边距
    lower = xy_all.min(axis=0)
    upper = xy_all.max(axis=0)
    margin = np.where(upper > lower, (upper - lower) * 0.15, 1.0)

    xlim = (lower[0] - margin[0], upper[0] + margin[0])
    ylim = (lower[1] - margin[1], upper[1] + margin[1])

    plt.rcParams["font.family"] = ["Times New Roman", "DejaVu Serif"]

    fig, axes = plt.subplots(
        2, 2, figsize=(12, 10), sharex=True, sharey=True,
    )
    axes = axes.flatten()

    # 每个子图复用同一个 old_xy
    for ax, new_xy, label in zip(
        axes,
        [None, new_xy_1, new_xy_2, new_xy_3],
        ["(a)", "(b)", "(c)", "(d)"],
    ):
        plot_features_subplot(ax, old_xy, new_xy, label, xlim, ylim)

    # 从同时包含初始点和增强点的子图获取共享图例
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(
        handles, labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=2,
        fontsize=12,
        frameon=True,
        framealpha=0.9,
        edgecolor="black",
    )

    fig.tight_layout(rect=[0, 0.03, 1, 0.95])
    fig.savefig(
        output_path, dpi=300,
        bbox_inches="tight", pad_inches=0.1,
    )
    return fig, axes


if __name__ == "__main__":
    data_old = np.load("1.npy")
    data_new_1 = np.load("2.npy")
    data_new_2 = np.load("3.npy")
    data_new_3 = np.load("4.npy")

    create_visualization(data_old, data_new_1, data_new_2, data_new_3)
    plt.show()