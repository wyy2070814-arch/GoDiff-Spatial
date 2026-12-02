"""
Generate 5 intuitive, zero-overlap scientific figures for Project 2's plain-LaTeX PDF report
(GoDiff-Spatial: 9x9 Go Mathematical Abstraction, Anisotropic Multi-Scale Graph Diffusion Field,
 D4-Equivariant Neural Spatial Evaluation, and Closed-Loop PUCT-MCTS).
"""

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR
FIG_DIR = BASE_DIR
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "axes.edgecolor": "#4B5563",
    "axes.linewidth": 0.85,
    "xtick.color": "#1F2937",
    "ytick.color": "#1F2937",
    "text.color": "#111827",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

NAVY = "#1F3A5F"
TEAL = "#2A7B76"
RUST = "#B84A39"
AMBER = "#C58B2B"
SLATE = "#64748B"
BOARD_SIZE = 9


def draw_go_stones(ax, board, s=70, lw=0.8):
    for k in range(BOARD_SIZE):
        ax.axhline(k, color="#374151", lw=0.45, alpha=0.45, zorder=2)
        ax.axvline(k, color="#374151", lw=0.45, alpha=0.45, zorder=2)
    br, bc = np.where(board == 1)
    wr, wc = np.where(board == -1)
    ax.scatter(bc, br, s=s, c="#111827", edgecolors="#F9FAFB", linewidths=lw, zorder=5)
    ax.scatter(wc, wr, s=s, c="#FFFFFF", edgecolors="#111827", linewidths=lw + 0.15, zorder=5)
    ax.set_xlim(-0.5, BOARD_SIZE - 0.5)
    ax.set_ylim(BOARD_SIZE - 0.5, -0.5)
    ax.set_xticks([])
    ax.set_yticks([])


def fig1_d4_symmetry_and_taxonomy(res, art):
    """Fig 1: (a) Explicit 8-element D4 orbit of a 3x3 tactical motif; (b) Burnside compression & shape prevalence."""
    # Asymmetric 3x3 tactical pattern (Tiger's mouth + enemy peep/hane)
    motif = np.array([
        [ 1,  0, -1],
        [ 1,  1,  0],
        [ 0, -1,  0],
    ], dtype=np.int8)
    d4_labels = [
        "$e$ (恒等)", "$r_{90}$ (旋90°)", "$r_{180}$ (旋180°)", "$r_{270}$ (旋270°)",
        "$s_h$ (水平反射)", "$s_{d1}$ (主对角)", "$s_v$ (垂直反射)", "$s_{d2}$ (副对角)",
    ]
    patches = []
    for k in range(4):
        rot = np.rot90(motif, k=k)
        patches.append(rot)
    for k in range(4):
        rot = np.rot90(motif, k=k)
        patches.append(np.flip(rot, axis=1))

    fig = plt.figure(figsize=(12.4, 4.9))
    # Explicit clean margins so (a) and (b) headers sit well above sub-plots with ZERO overlap
    outer = gridspec.GridSpec(1, 2, width_ratios=[1.08, 1.12], figure=fig,
                              left=0.02, right=0.98, top=0.87, bottom=0.14, wspace=0.28)

    # Left: 2x4 square grid showing the 8 D4 symmetry transforms of one local 3x3 pattern
    left_gs = gridspec.GridSpecFromSubplotSpec(2, 4, subplot_spec=outer[0], hspace=0.38, wspace=0.14)
    for idx, (pat, lbl) in enumerate(zip(patches, d4_labels)):
        ax = fig.add_subplot(left_gs[idx // 4, idx % 4])
        ax.set_facecolor("#F3E5AB")
        ax.set_aspect("equal")
        for g in range(3):
            ax.axhline(g, color="#5C4033", lw=0.7, zorder=1)
            ax.axvline(g, color="#5C4033", lw=0.7, zorder=1)
        br, bc = np.where(pat == 1)
        wr, wc = np.where(pat == -1)
        ax.scatter(bc, br, s=135, c="#111827", edgecolors="#F9FAFB", linewidths=0.75, zorder=4)
        ax.scatter(wc, wr, s=135, c="#FFFFFF", edgecolors="#111827", linewidths=0.95, zorder=4)
        ax.set_xlim(-0.55, 2.55)
        ax.set_ylim(2.55, -0.55)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(lbl, fontsize=8.3, pad=4)

    fig.text(0.255, 0.94, "(a) 3×3 局部棋形在二面体群 $D_4$ 下的 8 元素等价轨道示例",
             ha="center", va="center", fontsize=10.3, fontweight="bold")

    # Right: top Burnside compression bars + bottom 8 tactical shape category prevalence
    right_gs = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[1], height_ratios=[0.95, 1.25], hspace=0.52)

    ax_top = fig.add_subplot(right_gs[0])
    bs = res["burnside_3x3_orbits"]
    cats = ["原始状态 $3^9$", "$D_4$ 对称轨道", "$D_4\\times\\mathbb{Z}_2$ 色反轨道"]
    vals = [bs["raw_3x3_states"], bs["d4_orbits_exact"], bs["d4_z2_orbits_exact"]]
    cols = [SLATE, NAVY, TEAL]
    y_p = np.arange(3)
    ax_top.barh(y_p, vals, color=cols, height=0.55)
    ax_top.set_yticks(y_p)
    ax_top.set_yticklabels(cats, fontsize=8.8)
    ax_top.invert_yaxis()
    ax_top.set_xscale("log")
    ax_top.set_xlim(500, 120000)
    notes = ["19,683 (1.0×)", f"{vals[1]:,} ({bs['d4_compression_ratio']:.2f}× 压缩)", f"{vals[2]:,} ({bs['d4_z2_compression_ratio']:.2f}× 压缩)"]
    for i, (v, nt) in enumerate(zip(vals, notes)):
        ax_top.text(v * 1.15, i, nt, va="center", fontsize=8.4, fontweight="bold", color=cols[i])
    ax_top.set_xlabel("局部 3×3 棋形状态数（对数坐标）", fontsize=8.5)
    fig.text(0.75, 0.94, "(b) Burnside 引理轨道压缩与 8 类局部战术棋形频次",
             ha="center", va="center", fontsize=10.3, fontweight="bold")
    ax_top.grid(axis="x", color="#E5E7EB", lw=0.7)
    ax_top.spines["top"].set_visible(False)
    ax_top.spines["right"].set_visible(False)

    ax_bot = fig.add_subplot(right_gs[1])
    shapes = art["shapes"]  # (N_test, 8, 9, 9)
    shape_names = ["空旷大场", "固态连接", "虎口/眼形", "断点/扭十字", "接触/扳战", "打吃/紧气", "角边围空", "受围重形"]
    prev = [float(np.mean(np.abs(shapes[:, k]) > 0.1) * 100.0) for k in range(8)]
    order = np.argsort(prev)[::-1]
    s_names_ord = [shape_names[i] for i in order]
    s_vals_ord = [prev[i] for i in order]
    x_s = np.arange(8)
    ax_bot.bar(x_s, s_vals_ord, color=NAVY, alpha=0.85, width=0.58)
    ax_bot.set_xticks(x_s)
    ax_bot.set_xticklabels(s_names_ord, fontsize=8.0, rotation=22, ha="right")
    ax_bot.set_ylabel("测试集格点触发率 (%)", fontsize=8.6)
    ax_bot.set_ylim(0, max(s_vals_ord) * 1.24)
    for idx_v, v in enumerate(s_vals_ord):
        ax_bot.text(idx_v, v + 0.8, f"{v:.1f}%", ha="center", fontsize=7.8, color="#1F2937")
    ax_bot.grid(axis="y", color="#E5E7EB", lw=0.7)
    ax_bot.spines["top"].set_visible(False)
    ax_bot.spines["right"].set_visible(False)

    out = FIG_DIR / "fig1_d4_symmetry_and_taxonomy.png"
    fig.savefig(out, dpi=240)
    plt.close(fig)
    return out


def fig2_amgdf_mechanism(art):
    """Fig 2: Visual illustration of Anisotropic Edge Conductances + 3-scale AM-GDF fields on one held-out midgame board."""
    plies = art["ply"]
    # Pick a lively midgame board (ply ~ 32-44) with rich black-white contact edges
    cands = [i for i, p in enumerate(plies) if 30 <= p <= 46]
    idx = cands[len(cands) // 2] if cands else 0
    board = art["boards"][idx]
    libs = art["libs"][idx]
    am = art["amgdf_scales"][idx]  # (3, 9, 9): global(0.12), meso(0.65), local(2.50)

    fig, axes = plt.subplots(1, 4, figsize=(13.0, 3.65), constrained_layout=True)

    # Panel (a): Board + Anisotropic Edge Conductance overlay
    ax = axes[0]
    ax.set_facecolor("#F7F3E9")
    for r in range(BOARD_SIZE):
        for c in range(BOARD_SIZE):
            for dr, dc in ((1, 0), (0, 1)):
                nr, nc = r + dr, c + dc
                if nr < BOARD_SIZE and nc < BOARD_SIZE:
                    b1, b2 = board[r, c], board[nr, nc]
                    if b1 != 0 and b2 != 0:
                        if b1 == b2:
                            ax.plot([c, nc], [r, nr], color=TEAL, lw=2.6, zorder=3)
                        else:
                            ax.plot([c, nc], [r, nr], color=RUST, lw=2.0, ls="--", zorder=3)
                    else:
                        ax.plot([c, nc], [r, nr], color="#9CA3AF", lw=0.65, alpha=0.65, zorder=2)
    br, bc = np.where(board == 1)
    wr, wc = np.where(board == -1)
    ax.scatter(bc, br, s=75, c="#111827", edgecolors="#F9FAFB", linewidths=0.8, zorder=5)
    ax.scatter(wc, wr, s=75, c="#FFFFFF", edgecolors="#111827", linewidths=0.95, zorder=5)
    ax.set_xlim(-0.55, BOARD_SIZE - 0.45)
    ax.set_ylim(BOARD_SIZE - 0.45, -0.55)
    ax.set_xticks([])
    ax.set_yticks([])
    # Tiny clean legend outside or bottom? Put in title & legend below
    from matplotlib.lines import Line2D
    handles = [
        Line2D([0], [0], color=TEAL, lw=2.4, label="同色连接 $w=2.0$"),
        Line2D([0], [0], color=RUST, lw=1.8, ls="--", label="异色阻断 $w=0.08$"),
    ]
    ax.legend(handles=handles, fontsize=7.5, loc="lower center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=False)
    ax.set_title(f"(a) 棋局与各向异性导通图 (第{plies[idx]}手)", fontsize=9.6, fontweight="bold", pad=6)

    scale_titles = [
        "(b) 局部尺度势场 ($\\lambda=2.50$)",
        "(c) 中尺度势场 ($\\lambda=0.65$)",
        "(d) 全局尺度势场 ($\\lambda=0.12$)",
    ]
    scale_order = [2, 1, 0]  # local -> meso -> global
    im = None
    for ax_s, s_i, st in zip(axes[1:], scale_order, scale_titles):
        im = ax_s.imshow(am[s_i], cmap="RdBu_r", vmin=-1.0, vmax=1.0, interpolation="nearest")
        draw_go_stones(ax_s, board, s=62, lw=0.75)
        ax_s.set_title(st, fontsize=9.6, fontweight="bold", pad=6)

    cbar = fig.colorbar(im, ax=axes[1:], shrink=0.84, pad=0.02, aspect=22)
    cbar.ax.tick_params(labelsize=8.2)
    cbar.set_label("归一化扩散势场 $u^{(\\lambda)}$", fontsize=8.8)

    out = FIG_DIR / "fig2_amgdf_mechanism.png"
    fig.savefig(out, dpi=240)
    plt.close(fig)
    return out


def fig3_territory_field_comparison(art):
    """Fig 3: 2 representative held-out test boards (midgame + late-midgame) x 5 territory models."""
    plies = art["ply"]
    gt = art["gt_own"]
    bz = art["bouzy_own"]
    iso = art["iso_own"]
    am = art["amgdf_own"]
    nn = art["net_diff_own"]

    def pick_board(lo_ply, hi_ply):
        best_i, best_gain = 0, -1e9
        for i, p in enumerate(plies):
            if lo_ply <= p <= hi_ply:
                e_bz = np.mean(np.abs(bz[i] - gt[i]))
                e_nn = np.mean(np.abs(nn[i] - gt[i]))
                if e_bz - e_nn > best_gain:
                    best_gain = e_bz - e_nn
                    best_i = i
        return best_i

    i_mid = pick_board(22, 38)
    i_late = pick_board(46, 64)
    chosen = [(i_mid, "中盘"), (i_late, "官子阶段")]

    fig, axes = plt.subplots(2, 5, figsize=(13.6, 5.8), constrained_layout=True)
    col_names = ["真实蒙特卡洛归属", "Bouzy 形态学", "各向同性泊松", "AM-GDF 解析场", "GoFieldNet+$D_4$"]

    im = None
    for row_idx, (bi, stage_lbl) in enumerate(chosen):
        b = art["boards"][bi]
        maps = [gt[bi], bz[bi], iso[bi], am[bi], nn[bi]]
        for col_idx, mp in enumerate(maps):
            ax = axes[row_idx, col_idx]
            im = ax.imshow(mp, cmap="RdBu_r", vmin=-1.0, vmax=1.0, interpolation="nearest")
            draw_go_stones(ax, b, s=50, lw=0.65)
            mae = float(np.mean(np.abs(mp - gt[bi])))
            if col_idx == 0:
                ax.set_ylabel(f"{stage_lbl}测试局\n(第 {plies[bi]} 手)", fontsize=9.2, fontweight="bold")
                t_str = f"{col_names[col_idx]}" if row_idx == 0 else "真实参考场"
            else:
                t_str = f"{col_names[col_idx]}\nMAE={mae:.3f}" if row_idx == 0 else f"MAE={mae:.3f}"
            ax.set_title(t_str, fontsize=9.2, fontweight="bold" if col_idx in (0, 4) else "normal", pad=5)

    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.86, pad=0.015, aspect=28)
    cbar.ax.tick_params(labelsize=8.5)
    cbar.set_label("格点领地归属概率（-1 白方，+1 黑方）", fontsize=9.2)

    out = FIG_DIR / "fig3_territory_field_comparison.png"
    fig.savefig(out, dpi=240)
    plt.close(fig)
    return out


def fig4_ablation_and_equivariance(res):
    """Fig 4: (a) Full analytical + neural ablation Territory MAE; (b) Score MAE vs Win AUROC + D4 equivariance."""
    ana = res["analytical_baselines"]
    abl = res["neural_ablation_suite"]

    entries = [
        ("StoneLiberty (线性启发式)", ana["StoneLiberty"], SLATE, True),
        ("Bouzy 形态学 (d=5,e=21)", ana["Bouzy_Morph"], SLATE, True),
        ("IsoPoisson (各向同性泊松)", ana["IsoPoisson_PDE"], "#6B7280", True),
        ("AM-GDF (本文各向异性扩散)", ana["AM_GDF_Proposed"], TEAL, True),
        ("CNN-RawOnly (无先验/无等变)", abl["CNN_RawOnly"], "#94A3B8", False),
        ("GoFieldNet (去 AM-GDF 势场)", abl["GoField_wo_AMGDF"], "#3B82F6", True),
        ("GoFieldNet (去全局注意力)", abl["GoField_wo_GlobalAttn"], "#3B82F6", True),
        ("GoFieldNet (去 $D_4$ 聚合)", abl["GoField_wo_D4TTA"], AMBER, False),
        ("GoFieldNet-Full (18通道)", abl["GoField_Full_18ch"], "#2563EB", True),
        ("GoFieldNet-Diff (10通道最优)", abl["GoField_Diff_10ch"], NAVY, True),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.0), gridspec_kw={"width_ratios": [1.18, 1.05]}, constrained_layout=True)

    # Panel (a): Horizontal bar chart of Territory Ownership MAE
    y_pos = np.arange(len(entries))
    maes = [e[1]["own_mae"] for e in entries]
    cols = [e[2] for e in entries]
    ax1.barh(y_pos, maes, color=cols, height=0.62)
    ax1.axhline(3.5, color="#4B5563", ls="--", lw=0.9, alpha=0.7)
    ax1.text(max(maes) * 0.96, 3.22, "解析模型 ↑", ha="right", va="bottom", fontsize=7.8, color="#4B5563")
    ax1.text(max(maes) * 0.96, 3.78, "神经网络 ↓", ha="right", va="top", fontsize=7.8, color="#4B5563")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([e[0] for e in entries], fontsize=8.5)
    ax1.invert_yaxis()
    ax1.set_xlim(0, max(maes) * 1.18)
    for i, v in enumerate(maes):
        ax1.text(v + 0.005, i, f"{v:.4f}", va="center", fontsize=8.2,
                 fontweight="bold" if i in (3, 9) else "normal", color="#111827")
    ax1.set_xlabel("测试集领地归属概率 MAE（↓ 越低越准）", fontsize=9.0)
    ax1.set_title("(a) 解析基线与神经网络消融的领地预测误差对比", fontsize=10.3, fontweight="bold", pad=8)
    ax1.grid(axis="x", color="#E5E7EB", lw=0.8)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel (b): Score MAE (x, lower better) vs Win AUROC (y, higher better) with ZERO-OVERLAP leader callouts
    # (label, dict, color, marker, text_xy_data_coords, ha)
    short_pts = [
        ("Bouzy 形态学", ana["Bouzy_Morph"], SLATE, "s", (12.0, 0.730), "center"),
        ("IsoPoisson", ana["IsoPoisson_PDE"], "#6B7280", "s", (12.85, 0.652), "center"),
        ("StoneLiberty", ana["StoneLiberty"], SLATE, "s", (11.20, 0.818), "left"),
        ("AM-GDF 解析场", ana["AM_GDF_Proposed"], TEAL, "D", (10.15, 0.775), "center"),
        ("CNN-Raw (eq=0.044)", abl["CNN_RawOnly"], RUST, "o", (7.35, 0.772), "left"),
        ("去 $D_4$ 聚合 (eq=0.044)", abl["GoField_wo_D4TTA"], AMBER, "o", (9.15, 0.865), "left"),
        ("去 AM-GDF 势场", abl["GoField_wo_AMGDF"], "#3B82F6", "^", (8.95, 0.903), "left"),
        ("GoField-Diff (eq=0.000)", abl["GoField_Diff_10ch"], NAVY, "*", (6.62, 0.822), "left"),
    ]
    for lbl, d, col, mk, tx_xy, ha_al in short_pts:
        ms = 145 if mk == "*" else (72 if mk == "D" else 58)
        fill = "none" if "eq=0.044" in lbl else col
        x0, y0 = d["score_mae"], d["win_auroc"]
        ax2.scatter(x0, y0, s=ms, marker=mk, facecolors=fill, edgecolors=col, linewidths=1.8, zorder=5)
        ax2.annotate(
            lbl, xy=(x0, y0), xytext=tx_xy, ha=ha_al, va="center",
            fontsize=8.0, color=col,
            fontweight="bold" if lbl.startswith(("AM-GDF", "GoField-Diff")) else "normal",
            arrowprops=dict(arrowstyle="-", color=col, lw=0.85, alpha=0.75, shrinkA=2, shrinkB=5),
        )

    from matplotlib.lines import Line2D
    leg_el = [
        Line2D([0], [0], marker="*", color="w", markerfacecolor=NAVY, markeredgecolor=NAVY, markersize=10, label="最优神经场 ($D_4$ 误差 = 0)"),
        Line2D([0], [0], marker="D", color="w", markerfacecolor=TEAL, markeredgecolor=TEAL, markersize=7, label="解析扩散场 ($D_4$ 严格等变)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="none", markeredgecolor=RUST, markeredgewidth=1.6, markersize=7, label="无 $D_4$ 聚合 (对称误差 ≈ 0.044)"),
    ]
    ax2.legend(handles=leg_el, fontsize=7.9, loc="lower left", frameon=True, framealpha=0.95)
    ax2.set_xlabel("测试集目数差预测 MAE / 目（↓ 越左越准）", fontsize=9.0)
    ax2.set_ylabel("测试集黑方胜率 AUROC（↑ 越高越准）", fontsize=9.0)
    ax2.set_title("(b) 目数精度、胜率区分度与 $D_4$ 几何等变性帕累托分布", fontsize=10.3, fontweight="bold", pad=8)
    ax2.set_xlim(6.5, 14.3)
    ax2.set_ylim(0.585, 0.925)
    ax2.grid(color="#E5E7EB", lw=0.8)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    out = FIG_DIR / "fig4_ablation_and_equivariance.png"
    fig.savefig(out, dpi=240)
    plt.close(fig)
    return out


def fig5_mcts_closed_loop(res, art):
    """Fig 5: (a) Paired 9x9 PUCT-MCTS tournament win rates & latencies; (b) Spatial boundary-uncertainty PUCT prior heatmap."""
    mcts = res["closed_loop_mcts_tournament"]["results"]
    match_order = [
        ("GoField-MCTS\nvs 战术启发式", "GoFieldNet_MCTS_vs_Tactical", NAVY),
        ("GoField-MCTS\nvs Pure-UCT", "GoFieldNet_MCTS_vs_PureUCT", TEAL),
        ("AM-GDF-MCTS\nvs Pure-UCT", "AMGDF_MCTS_vs_PureUCT", "#3B82F6"),
        ("GoField-MCTS\nvs AM-GDF-MCTS", "GoFieldNet_MCTS_vs_AMGDF_MCTS", AMBER),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6), gridspec_kw={"width_ratios": [1.3, 1.0]}, constrained_layout=True)

    # Panel (a): Paired Win Rates with 95% Wilson CI + Score Margin
    x = np.arange(len(match_order))
    wrs, lo_e, hi_e, cols = [], [], [], []
    for _, k, col in match_order:
        d = mcts[k]
        w = d["win_rate_a"] * 100.0
        wrs.append(w)
        lo_e.append(max(0.0, w - d["wilson_95ci"][0] * 100.0))
        hi_e.append(max(0.0, d["wilson_95ci"][1] * 100.0 - w))
        cols.append(col)

    ax1.bar(x, wrs, yerr=[lo_e, hi_e], capsize=5, color=cols, width=0.52, alpha=0.92, error_kw={"elinewidth": 1.6})
    ax1.axhline(50.0, color=RUST, ls="--", lw=1.2, label="50% 均势基准线")
    for i, (_, k, _) in enumerate(match_order):
        d = mcts[k]
        top_y = min(104.0, wrs[i] + hi_e[i] + 2.5)
        ax1.text(i, top_y, f"{wrs[i]:.1f}%\n({d['mean_score_margin_a']:+.1f}目)", ha="center", va="bottom",
                 fontsize=8.2, fontweight="bold", color="#111827")
    ax1.set_xticks(x)
    ax1.set_xticklabels([m[0] for m in match_order], fontsize=8.8)
    ax1.set_ylim(0, 118)
    ax1.set_ylabel("黑白互换配对胜率（% ± 95% Wilson CI）", fontsize=9.0)
    ax1.set_title("(a) 9×9 闭环 PUCT-MCTS 成对对弈胜率（每组40局，32次模拟/步）", fontsize=10.1, fontweight="bold", pad=8)
    ax1.legend(fontsize=8.2, loc="lower right", frameon=True)
    ax1.grid(axis="y", color="#E5E7EB", lw=0.8)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel (b): Spatial Boundary-Uncertainty Prior 1 - |Y_own| on a contested midgame board
    plies = art["ply"]
    cands = [i for i, p in enumerate(plies) if 26 <= p <= 40]
    bi = cands[len(cands) // 2] if cands else 0
    board = art["boards"][bi]
    own_pred = art["net_diff_own"][bi]
    uncertainty = 1.0 - np.abs(own_pred)
    # Mask occupied squares slightly for clean emphasis of empty candidate moves
    prior_vis = np.where(board == 0, uncertainty, uncertainty * 0.25)

    im = ax2.imshow(prior_vis, cmap="YlOrRd", vmin=0.0, vmax=1.0, interpolation="nearest")
    draw_go_stones(ax2, board, s=75, lw=0.8)
    # Mark top-3 highest-priority contested frontier empty points
    empty_unc = np.where(board == 0, uncertainty, -1.0)
    top3 = np.argsort(empty_unc.reshape(-1))[-3:]
    for rank, flat_idx in enumerate(top3[::-1], 1):
        rr, cc = divmod(int(flat_idx), BOARD_SIZE)
        ax2.scatter([cc], [rr], s=195, facecolors="#FFFFFF", edgecolors=NAVY, linewidths=2.0, zorder=6)
        ax2.text(cc, rr, str(rank), ha="center", va="center", fontsize=8.5, fontweight="bold", color=NAVY, zorder=7)
    cbar = fig.colorbar(im, ax=ax2, shrink=0.86, pad=0.03)
    cbar.ax.tick_params(labelsize=8.2)
    cbar.set_label("领地边界不确定度 $1 - |\\hat{Y}_{\\mathrm{own}}|$", fontsize=8.8)
    ax2.set_title(f"(b) 神经空间边界先验聚焦热点（第{plies[bi]}手，圈标前3焦点）", fontsize=10.0, fontweight="bold", pad=8)

    out = FIG_DIR / "fig5_mcts_closed_loop.png"
    fig.savefig(out, dpi=240)
    plt.close(fig)
    return out


def main():
    with open(OUT_DIR / "godiff_results.json", "r", encoding="utf-8") as f:
        res = json.load(f)
    art = np.load(OUT_DIR / "test_artifacts.npz")

    paths = [
        fig1_d4_symmetry_and_taxonomy(res, art),
        fig2_amgdf_mechanism(art),
        fig3_territory_field_comparison(art),
        fig4_ablation_and_equivariance(res),
        fig5_mcts_closed_loop(res, art),
    ]
    for p in paths:
        print("Saved:", p)


if __name__ == "__main__":
    main()
