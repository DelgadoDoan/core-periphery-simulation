import os
import numpy as np
import matplotlib.pyplot as plt
from utils import (
    make_ideal_cp,
    make_edits,
    compute_metrics,
)


# define cp ranges
core_sizes = range(2, 101)
periphery_sizes = range(2, 101)

# scp plots dir
save_dir = "plots\\scp"
os.makedirs(save_dir, exist_ok=True)

# edit factors (e.g. edit_factor * no. of editable branches)
edit_factors = [0, 0.25, 0.5, 0.75]

for edit_factor in edit_factors:
    edit_dir = os.path.join(save_dir, f"edit_factor={edit_factor}")
    os.makedirs(edit_dir, exist_ok=True)

    num_edits = lambda c, p: int(((c + p) ** 2 - (c + p)) * edit_factor)

    metrics_grid = [
        [compute_metrics(make_edits(make_ideal_cp([(i, j)]), num_edits(i, j)))
         for j in periphery_sizes]
        for i in core_sizes
    ]

    top4_grids = [np.zeros((len(core_sizes), len(periphery_sizes))) for _ in range(4)]
    zeros_grid   = np.zeros((len(core_sizes), len(periphery_sizes)))
    neg_ones_grid = np.zeros((len(core_sizes), len(periphery_sizes)))

    for i_idx, row in enumerate(metrics_grid):
        for j_idx, m in enumerate(row):
            top4 = np.sort(np.abs(m.eigenvalues))[::-1][:4]
            for k in range(4):
                top4_grids[k][i_idx, j_idx] = top4[k]
            zeros_grid[i_idx, j_idx]   = np.sum(np.isclose(m.eigenvalues, 0.0, atol=1e-8))
            neg_ones_grid[i_idx, j_idx] = np.sum(np.isclose(m.eigenvalues, -1.0, atol=1e-8))

    xticks = list(range(2, max(periphery_sizes)+1, 10))
    yticks = list(range(2, max(core_sizes)+1, 10))

    # top 4 real eigenvalues in terms of magnitude
    fig, axes = plt.subplots(2, 2, figsize=(12,10))
    axes = axes.flatten()

    for k, ax in enumerate(axes, start=1):
        im = ax.imshow(top4_grids[k-1], origin="lower", aspect="auto", cmap="viridis",
                       extent=[min(periphery_sizes)-0.5, max(periphery_sizes)+0.5,
                               min(core_sizes)-0.5, max(core_sizes)+0.5])
        ax.set_title(f"Top {k} Real Eigenvalue by Magnitude")
        ax.set_xlabel("Periphery size (p)")
        ax.set_ylabel("Core size (c)")
        ax.set_xticks(xticks)
        ax.set_yticks(yticks)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    plt.tight_layout()
    plt.savefig(os.path.join(edit_dir, f"top4_eigen.png"), dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {os.path.join(edit_dir, f'top4_eigen.png')}")

    # 0 and -1 eigenvalue counts
    for grid, name in [(zeros_grid, "zeros_count"), (neg_ones_grid, "neg_ones_count")]:
        plt.figure(figsize=(6,5))
        im = plt.imshow(grid, origin="lower", aspect="auto", cmap="magma",
                        extent=[min(periphery_sizes)-0.5, max(periphery_sizes)+0.5,
                                min(core_sizes)-0.5, max(core_sizes)+0.5])
        plt.colorbar(im, label=f"Count of {name.replace('_',' ')}")
        plt.xlabel("Periphery size (p)")
        plt.ylabel("Core size (c)")
        plt.title(f"{name.replace('_',' ').title()} (edit_factor={edit_factor})")
        plt.xticks(xticks)
        plt.yticks(yticks)
        plt.tight_layout()
        fname = f"{name}.png"
        plt.savefig(os.path.join(edit_dir, fname), dpi=300, bbox_inches="tight")
        plt.close()
        print(f"Saved: {os.path.join(edit_dir, fname)}")
