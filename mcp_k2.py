import os
import numpy as np
import matplotlib.pyplot as plt
from utils import (
    make_ideal_cp,
    make_edits,
    make_edits_no_intercore,
    compute_metrics,
)

# test cases (k = 2)
cases = [
    [(2, 3), (3, 2)],
    [(2, 3), (51, 50)], 
    [(49, 48), (51, 50)],
    [(2, 50), (49, 3)],
    [(2, 2), (100, 100)],
    [(2, 100), (100, 2)],
]

# edit factors
edit_factors = [0, 0.25, 0.5, 0.75]

# two modes for with intercore edits and no intercore edits
modes = {
    "no_intercore_edits": {
        "save_dir": "plots\\mcp_k2\\no_intercore_edits",
        "edit_func": make_edits_no_intercore,
        "num_edits": lambda blocks, factor: int(
            ((sum(c + p for c, p in blocks) * (sum(c + p for c, p in blocks) - 1)) // 2
             - (blocks[0][0] + blocks[0][1]) * (blocks[1][0] + blocks[1][1])) * factor
        ),
        "fname": lambda factor: f"edit_factor={factor}.png"
    },
    "with_intercore_edits": {
        "save_dir": "plots\\mcp_k2\\with_intercore_edits",
        "edit_func": make_edits,
        "num_edits": lambda blocks, factor: int(
            (sum(c + p for c, p in blocks) ** 2 - sum(c + p for c, p in blocks)) * factor
        ),
        "fname": lambda factor: f"edit_factor={factor}.png"
    }
}

for mode_name, config in modes.items():
    os.makedirs(config["save_dir"], exist_ok=True)

    for edit_factor in edit_factors:
        fig, axes = plt.subplots(len(cases), 2, figsize=(10, 4*len(cases)))
        if len(cases) == 1:
            axes = np.array([axes])

        for case_idx, blocks in enumerate(cases):
            case_name = ", ".join([f"(c={c},p={p})" for c, p in blocks])
            n = sum(c + p for c, p in blocks)

            num_edits = config["num_edits"](blocks, edit_factor)

            A = make_ideal_cp(blocks)
            A = config["edit_func"](A, num_edits)

            m = compute_metrics(A)

            # top 4 real eigenvalues in terms of magnitude
            ax_left = axes[case_idx, 0]
            top4 = np.sort(np.abs(m.eigenvalues))[::-1][:4]
            ax_left.bar(range(1, 5), top4)
            ax_left.set_title(
                f"Case {case_idx+1}: {case_name}\nTop 4 Real Eigenvalues by Magnitude\n(edit_factor={edit_factor})"
            )
            ax_left.set_xlabel("Rank")
            ax_left.set_ylabel("|λ|")

            # 0 and -1 eigenvalue counts
            ax_right = axes[case_idx, 1]
            ax_right.bar(["0s", "-1s"], [m.zeros, m.neg_ones])
            ax_right.set_title(
                f"Case {case_idx+1}: {case_name}\nCounts (edit_factor={edit_factor})"
            )
            ax_right.set_ylabel("Count")

        plt.tight_layout()
        fname = config["fname"](edit_factor)
        out_path = os.path.join(config["save_dir"], fname)
        plt.savefig(out_path, dpi=300)
        plt.close()
        print(f"Saved: {out_path}")
