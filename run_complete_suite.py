"""
Fast Parallelized End-to-End Experimental Suite for Project 2: GoDiff-Spatial
(XMU Undergraduate Innovation Project: "AlphaGo's Winning Path in Go", Wei Yuyang)

Key Engineering Features:
- Multi-process 9x9 Go dataset generation (6 workers -> 300 independent games, 1,500 states,
  strict game-level split, cached to outputs/go9x9_dataset.npz).
- Vectorized dense 81x81 LAPACK solver for Anisotropic Multi-Scale Graph Diffusion Field (AM-GDF).
- 6-variant PyTorch CUDA GPU ablation suite on RTX 4050 (saving best checkpoints & test maps).
- Parallelized 6-worker Closed-Loop 9x9 PUCT-MCTS Paired Tournament (40 games/matchup, 160 games total)
  comparing Pure-UCT (rollouts) vs AM-GDF-MCTS (pure PDE value + boundary uncertainty prior) vs
  GoFieldNet-MCTS (pure AlphaZero-style neural leaf value + boundary uncertainty prior), recording
  paired win rates, Wilson 95% CIs, score margins, and move latency (ms/move).
"""

import json
import math
import os
import pickle
import random
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, brier_score_loss

from go_engine import (
    GoBoard9x9,
    BOARD_SIZE,
    N_CELLS,
    KOMI,
    choose_tactical_move,
    tactical_rollout,
    estimate_ground_truth,
)
from shape_and_diffusion import (
    verify_burnside_3x3_orbits,
    d4_transforms_2d,
    d4_inverse_2d,
    extract_local_shape_taxonomy,
    anisotropic_multiscale_diffusion,
    build_feature_tensor_and_baselines,
    fit_and_eval_analytical_models,
)

OUT_DIR = Path(__file__).resolve().parent
OUT_DIR.mkdir(parents=True, exist_ok=True)


def set_all_seeds(seed: int = 20261202):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# 1. Parallel Dataset Worker
# ---------------------------------------------------------------------------
def _gen_game_chunk(args):
    gid_start, gid_end, states_per_game, n_rollouts, base_seed = args
    rng = random.Random(base_seed + gid_start * 131)
    boards, to_plays, game_ids, plies = [], [], [], []
    libs_list, sizes_list = [], []
    gt_owns, gt_scores, gt_wins = [], [], []

    for gid in range(gid_start, gid_end):
        g = GoBoard9x9()
        eps = rng.choice([0.08, 0.15, 0.24, 0.35])
        snapshots = []
        while g.passes < 2 and g.move_count < 86:
            mv = choose_tactical_move(g, rng, epsilon=eps)
            g.play(mv)
            if 6 <= g.move_count <= 68 and g.passes == 0:
                snapshots.append(g.copy())

        if len(snapshots) < states_per_game:
            chosen = snapshots
        else:
            idxs = np.linspace(0, len(snapshots) - 1, states_per_game, dtype=int)
            chosen = [snapshots[int(k)] for k in idxs]

        for snap in chosen:
            own, sc, wp = estimate_ground_truth(snap, n_rollouts=n_rollouts, rng=rng)
            lib_arr, size_arr = snap.chain_liberty_arrays()
            boards.append(snap.to_numpy())
            to_plays.append(snap.to_play)
            game_ids.append(gid)
            plies.append(snap.move_count)
            libs_list.append(lib_arr)
            sizes_list.append(size_arr)
            gt_owns.append(own)
            gt_scores.append(sc)
            gt_wins.append(wp)

    return (boards, to_plays, game_ids, plies, libs_list, sizes_list, gt_owns, gt_scores, gt_wins)


def build_or_load_dataset(n_games=300, states_per_game=5, n_rollouts=24, seed=20261202, n_workers=6):
    cache_path = OUT_DIR / "go9x9_dataset.npz"
    if cache_path.exists():
        data = np.load(cache_path)
        return {k: data[k] for k in data.files}

    chunk_size = (n_games + n_workers - 1) // n_workers
    tasks = []
    for w in range(n_workers):
        gs = w * chunk_size
        ge = min(n_games, gs + chunk_size)
        if gs < ge:
            tasks.append((gs, ge, states_per_game, n_rollouts, seed))

    parts = []
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for res in ex.map(_gen_game_chunk, tasks):
            parts.append(res)

    keys = ["boards", "to_play", "game_id", "ply", "libs", "chain_sizes", "gt_own", "gt_score", "gt_win"]
    merged = {}
    for k_idx, k in enumerate(keys):
        items = [x for p in parts for x in p[k_idx]]
        merged[k] = np.stack(items, axis=0) if k in ("boards", "libs", "chain_sizes", "gt_own") else np.array(items)

    merged["boards"] = merged["boards"].astype(np.int8)
    merged["to_play"] = merged["to_play"].astype(np.int8)
    merged["game_id"] = merged["game_id"].astype(np.int32)
    merged["ply"] = merged["ply"].astype(np.int32)
    merged["libs"] = merged["libs"].astype(np.int32)
    merged["chain_sizes"] = merged["chain_sizes"].astype(np.int32)
    merged["gt_own"] = merged["gt_own"].astype(np.float32)
    merged["gt_score"] = merged["gt_score"].astype(np.float32)
    merged["gt_win"] = merged["gt_win"].astype(np.float32)

    np.savez_compressed(cache_path, **merged)
    return merged


# ---------------------------------------------------------------------------
# 2. PyTorch Architecture: GoFieldNet
# ---------------------------------------------------------------------------
class LocalRefocusBlock(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.conv1 = nn.Conv2d(ch, ch, kernel_size=3, padding=1, bias=False)
        self.gn1 = nn.GroupNorm(8, ch)
        self.conv2 = nn.Conv2d(ch, ch, kernel_size=3, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(8, ch)
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(ch, ch // 4, 1),
            nn.GELU(),
            nn.Conv2d(ch // 4, ch, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        h = F.gelu(self.gn1(self.conv1(x)))
        h = self.gn2(self.conv2(h))
        h = h * self.se(h)
        return F.gelu(x + h)


class GlobalSpatialAttention(nn.Module):
    def __init__(self, ch: int, n_heads: int = 4):
        super().__init__()
        self.norm1 = nn.LayerNorm(ch)
        self.attn = nn.MultiheadAttention(ch, num_heads=n_heads, batch_first=True, dropout=0.05)
        self.norm2 = nn.LayerNorm(ch)
        self.ffn = nn.Sequential(
            nn.Linear(ch, ch * 2),
            nn.GELU(),
            nn.Linear(ch * 2, ch),
        )
        rr, cc = np.meshgrid(np.arange(BOARD_SIZE), np.arange(BOARD_SIZE), indexing="ij")
        d_center = np.sqrt((rr - 4.0) ** 2 + (cc - 4.0) ** 2) / 5.66
        d_edge = np.minimum(np.minimum(rr, 8 - rr), np.minimum(cc, 8 - cc)) / 4.0
        d_corner = np.minimum(
            np.minimum(rr + cc, rr + (8 - cc)),
            np.minimum((8 - rr) + cc, (8 - rr) + (8 - cc)),
        ) / 8.0
        pos_inv = np.stack([d_center, d_edge, d_corner], axis=-1).reshape(N_CELLS, 3)
        self.register_buffer("pos_inv", torch.tensor(pos_inv, dtype=torch.float32))
        self.pos_proj = nn.Linear(3, ch)

    def forward(self, x):
        B, C, H, W = x.shape
        tok = x.flatten(2).transpose(1, 2)
        tok = tok + self.pos_proj(self.pos_inv).unsqueeze(0)
        h = self.norm1(tok)
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        tok = tok + attn_out
        tok = tok + self.ffn(self.norm2(tok))
        return tok.transpose(1, 2).reshape(B, C, H, W)


class GoFieldNet(nn.Module):
    def __init__(self, in_ch: int, hidden: int = 64, use_global_attn: bool = True, n_blocks: int = 3):
        super().__init__()
        self.in_ch = in_ch
        self.use_global_attn = use_global_attn
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, hidden, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, hidden),
            nn.GELU(),
        )
        self.local_branch = nn.Sequential(*[LocalRefocusBlock(hidden) for _ in range(n_blocks)])
        if use_global_attn:
            self.global_branch = nn.Sequential(
                GlobalSpatialAttention(hidden, n_heads=4),
                GlobalSpatialAttention(hidden, n_heads=4),
            )
            self.gate = nn.Sequential(
                nn.Conv2d(hidden * 2, hidden, kernel_size=1),
                nn.Sigmoid(),
            )
            self.fuse = nn.Sequential(
                nn.Conv2d(hidden, hidden, kernel_size=3, padding=1, bias=False),
                nn.GroupNorm(8, hidden),
                nn.GELU(),
            )
        self.own_head = nn.Sequential(
            nn.Conv2d(hidden, hidden // 2, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(hidden // 2, 1, kernel_size=1),
            nn.Tanh(),
        )
        self.global_mlp = nn.Sequential(
            nn.Linear(hidden * 2 + 2, hidden),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(hidden, 2),
        )

    def forward(self, x):
        h0 = self.stem(x)
        h_loc = self.local_branch(h0)
        if self.use_global_attn:
            h_glob = self.global_branch(h0)
            alpha = self.gate(torch.cat([h_loc, h_glob], dim=1))
            h = self.fuse(alpha * h_loc + (1.0 - alpha) * h_glob)
        else:
            h = h_loc
        own_map = self.own_head(h).squeeze(1)
        own_integral = own_map.sum(dim=(1, 2)) - KOMI
        h_avg = h.mean(dim=(2, 3))
        h_max = h.amax(dim=(2, 3))
        tp = x[:, 6, 0, 0] if x.shape[1] > 6 else torch.zeros_like(own_integral)
        g_in = torch.cat([h_avg, h_max, (own_integral / 20.0).unsqueeze(1), tp.unsqueeze(1)], dim=1)
        g_out = self.global_mlp(g_in)
        score_pred = own_integral + 5.0 * torch.tanh(g_out[:, 0])
        win_logit = g_out[:, 1]
        return own_map, score_pred, win_logit


def d4_augment_batch(x: torch.Tensor, own: torch.Tensor):
    k = random.randint(0, 3)
    if k > 0:
        x = torch.rot90(x, k=k, dims=(-2, -1))
        own = torch.rot90(own, k=k, dims=(-2, -1))
    if random.randint(0, 1) == 1:
        x = torch.flip(x, dims=(-1,))
        own = torch.flip(own, dims=(-1,))
    return x, own


@torch.no_grad()
def predict_model(model: nn.Module, x_np: np.ndarray, device: torch.device, use_d4_tta: bool = True, batch_size: int = 128):
    model.eval()
    N = len(x_np)
    own_preds = np.zeros((N, BOARD_SIZE, BOARD_SIZE), dtype=np.float32)
    score_preds = np.zeros(N, dtype=np.float32)
    win_preds = np.zeros(N, dtype=np.float32)

    for start in range(0, N, batch_size):
        xb = x_np[start:start + batch_size]
        if not use_d4_tta:
            xt = torch.from_numpy(xb).to(device)
            om, sc, wl = model(xt)
            own_preds[start:start + len(xb)] = om.cpu().numpy()
            score_preds[start:start + len(xb)] = sc.cpu().numpy()
            win_preds[start:start + len(xb)] = torch.sigmoid(wl).cpu().numpy()
        else:
            om_acc = np.zeros((len(xb), BOARD_SIZE, BOARD_SIZE), dtype=np.float32)
            sc_acc = np.zeros(len(xb), dtype=np.float32)
            wp_acc = np.zeros(len(xb), dtype=np.float32)
            for t_idx, xt_np in enumerate(d4_transforms_2d(xb)):
                xt = torch.from_numpy(np.ascontiguousarray(xt_np)).to(device)
                om, sc, wl = model(xt)
                om_acc += d4_inverse_2d(om.cpu().numpy(), t_idx)
                sc_acc += sc.cpu().numpy()
                wp_acc += torch.sigmoid(wl).cpu().numpy()
            own_preds[start:start + len(xb)] = om_acc / 8.0
            score_preds[start:start + len(xb)] = sc_acc / 8.0
            win_preds[start:start + len(xb)] = wp_acc / 8.0
    return own_preds, score_preds, win_preds


def measure_d4_equivariance_error(model: nn.Module, x_sample: np.ndarray, device: torch.device, use_d4_tta: bool):
    base_own, base_sc, _ = predict_model(model, x_sample, device, use_d4_tta=use_d4_tta)
    errs_own, errs_sc = [], []
    for t_idx, xt in enumerate(d4_transforms_2d(x_sample)):
        if t_idx == 0:
            continue
        om, sc, _ = predict_model(model, np.ascontiguousarray(xt), device, use_d4_tta=use_d4_tta)
        errs_own.append(float(np.mean(np.abs(d4_inverse_2d(om, t_idx) - base_own))))
        errs_sc.append(float(np.mean(np.abs(sc - base_sc))))
    return round(float(np.mean(errs_own)), 6), round(float(np.mean(errs_sc)), 6)


def train_variant(name, feats, ds, train_idx, val_idx, test_idx, channel_indices, use_global_attn, use_d4_tta, device, epochs=45, lr=1.8e-3, seed=20261202):
    set_all_seeds(seed)
    X_tr = feats[train_idx][:, channel_indices]
    X_va = feats[val_idx][:, channel_indices]
    X_te = feats[test_idx][:, channel_indices]

    model = GoFieldNet(in_ch=len(channel_indices), hidden=64, use_global_attn=use_global_attn, n_blocks=3).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    X_tr_t = torch.from_numpy(X_tr).to(device)
    own_tr_t = torch.from_numpy(ds["gt_own"][train_idx]).to(device)
    sc_tr_t = torch.from_numpy(ds["gt_score"][train_idx]).to(device)
    win_tr_t = torch.from_numpy(ds["gt_win"][train_idx]).to(device)

    X_va_t = torch.from_numpy(X_va).to(device)
    own_va_t = torch.from_numpy(ds["gt_own"][val_idx]).to(device)
    sc_va_t = torch.from_numpy(ds["gt_score"][val_idx]).to(device)
    win_va_t = torch.from_numpy(ds["gt_win"][val_idx]).to(device)

    best_val = float("inf")
    best_state = None
    bs = 64
    t0 = time.time()
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(X_tr_t), device=device)
        for s in range(0, len(X_tr_t), bs):
            idx = perm[s:s + bs]
            xb, ob = d4_augment_batch(X_tr_t[idx], own_tr_t[idx])
            om, sc, wl = model(xb)
            loss = (
                2.5 * F.smooth_l1_loss(om, ob, beta=0.15)
                + 0.8 * F.smooth_l1_loss(sc / 10.0, sc_tr_t[idx] / 10.0, beta=0.25)
                + 0.5 * F.binary_cross_entropy_with_logits(wl, win_tr_t[idx])
            )
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            om_v, sc_v, wl_v = model(X_va_t)
            v_loss = (
                2.5 * F.smooth_l1_loss(om_v, own_va_t, beta=0.15)
                + 0.8 * F.smooth_l1_loss(sc_v / 10.0, sc_va_t / 10.0, beta=0.25)
                + 0.5 * F.binary_cross_entropy_with_logits(wl_v, win_va_t)
            ).item()
            if v_loss < best_val:
                best_val = v_loss
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    train_sec = time.time() - t0
    model.load_state_dict(best_state)
    pred_own, pred_sc, pred_win = predict_model(model, X_te, device, use_d4_tta=use_d4_tta)
    gt_own_te = ds["gt_own"][test_idx]
    gt_sc_te = ds["gt_score"][test_idx]
    gt_win_bin = (ds["gt_win"][test_idx] >= 0.5).astype(int)
    decisive = np.abs(gt_own_te) >= 0.25
    pw = np.clip(pred_win, 1e-5, 1.0 - 1e-5)
    eq_own, eq_sc = measure_d4_equivariance_error(model, X_te[:24], device, use_d4_tta=use_d4_tta)

    metrics = {
        "n_params": int(n_params),
        "train_sec": round(train_sec, 2),
        "own_mae": round(float(np.mean(np.abs(pred_own - gt_own_te))), 4),
        "own_acc": round(float(np.mean((pred_own[decisive] >= 0) == (gt_own_te[decisive] >= 0))), 4),
        "score_mae": round(float(np.mean(np.abs(pred_sc - gt_sc_te))), 3),
        "score_rmse": round(float(np.sqrt(np.mean((pred_sc - gt_sc_te) ** 2))), 3),
        "win_auroc": round(float(roc_auc_score(gt_win_bin, pw)), 4),
        "win_brier": round(float(brier_score_loss(gt_win_bin, pw)), 4),
        "d4_equiv_err_own": eq_own,
        "d4_equiv_err_score": eq_sc,
    }
    print(f"  [{name:26s}] own_MAE={metrics['own_mae']:.4f} acc={metrics['own_acc']:.4f} "
          f"sc_MAE={metrics['score_mae']:.3f} AUROC={metrics['win_auroc']:.4f} eq_err={eq_own:.5f} ({train_sec:.1f}s)")
    return model, metrics, (pred_own, pred_sc, pred_win)


# ---------------------------------------------------------------------------
# 3. Fast Parallel Closed-Loop 9x9 Go PUCT-MCTS (Pure AlphaZero Value Mode!)
# ---------------------------------------------------------------------------
def build_10ch_feature(game: GoBoard9x9):
    """Fast 10-channel feature (7 raw stone/liberty/size/side + 3-scale AM-GDF) for GoField-Diff."""
    b = game.to_numpy()
    l, sz = game.chain_liberty_arrays()
    feat = np.zeros((10, BOARD_SIZE, BOARD_SIZE), dtype=np.float32)
    feat[0] = (b == 1).astype(np.float32)
    feat[1] = (b == -1).astype(np.float32)
    sign = b.astype(np.float32)
    feat[2] = sign * (l == 1).astype(np.float32)
    feat[3] = sign * (l == 2).astype(np.float32)
    feat[4] = sign * (l >= 3).astype(np.float32)
    feat[5] = sign * (np.log1p(sz.astype(np.float32)) / 3.0)
    feat[6] = float(game.to_play)
    feat[7:10] = anisotropic_multiscale_diffusion(b, l)
    return feat


class MCTSNode:
    __slots__ = ("parent", "move", "to_play", "prior", "visits", "value_sum", "children")

    def __init__(self, parent, move, to_play, prior=1.0):
        self.parent = parent
        self.move = move
        self.to_play = to_play
        self.prior = prior
        self.visits = 0
        self.value_sum = 0.0
        self.children = None

    def q_value(self):
        return 0.0 if self.visits == 0 else self.value_sum / self.visits


class FastMCTSAgent:
    """
    Pure AlphaZero-style leaf evaluation vs Pure UCT rollout under equal simulation budget:
      - 'tactical':   0-sim tactical heuristic policy
      - 'pure_uct':   n_sims tactical rollouts/move, uniform prior
      - 'am_gdf':     n_sims pure analytical AM-GDF leaf evaluations/move + boundary-uncertainty prior (0 rollouts!)
      - 'gofield':    n_sims pure GoFieldNet (10-ch Diff+Attn) leaf evaluations/move + boundary-uncertainty prior (0 rollouts!)
    """
    def __init__(self, mode: str, n_sims: int = 32, c_puct: float = 1.4, model=None, amgdf_params=None, seed: int = 42):
        self.mode = mode
        self.n_sims = n_sims
        self.c_puct = c_puct
        self.model = model
        self.amgdf_params = amgdf_params
        self.rng = random.Random(seed)
        self._cache = {}
        self.total_move_ms = 0.0
        self.n_moves = 0

    def _eval_leaf(self, game: GoBoard9x9):
        if self.mode == "pure_uct":
            _, sc = tactical_rollout(game, self.rng, max_plies=96, epsilon=0.18)
            return (1.0 if sc > 0.0 else 0.0), np.ones(N_CELLS, dtype=np.float32)

        key = (tuple(game.board), game.to_play)
        hit = self._cache.get(key)
        if hit is not None:
            return hit
        if len(self._cache) > 6000:
            self._cache.clear()

        if self.mode == "am_gdf":
            b = game.to_numpy()
            l, _ = game.chain_liberty_arrays()
            am = anisotropic_multiscale_diffusion(b, l)  # (3, 9, 9)
            w_cell, b_cell, w_win, b_win = self.amgdf_params
            # Fast linear ownership map from [board, lib1, am0, am1, am2]
            sign = b.astype(np.float32)
            x_cell = np.stack([sign, sign * (l == 1).astype(np.float32), am[0], am[1], am[2]], axis=-1)
            own = np.clip(x_cell @ w_cell + b_cell, -1.0, 1.0)
            gvec = np.array([own.sum(), am[0].sum(), am[1].sum(), am[2].sum(), float(game.to_play)], dtype=np.float32)
            logit = float(gvec @ w_win + b_win)
            v_black = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, logit))))
            priors = np.clip(1.15 - np.abs(own), 0.12, 1.2).reshape(-1).astype(np.float32)
            res = (v_black, priors)
            self._cache[key] = res
            return res

        # GoFieldNet (10-ch pure neural leaf evaluation on CPU!)
        feat = build_10ch_feature(game)
        with torch.no_grad():
            xt = torch.from_numpy(feat[None])
            om, _, wl = self.model(xt)
            own = om[0].numpy()
            v_black = float(torch.sigmoid(wl[0]).item())
        # Spatial boundary-uncertainty prior: concentrate search on contested borders + atari urgency
        atari_boost = 0.25 * np.abs(feat[2])
        priors = np.clip(1.12 - np.abs(own) + atari_boost, 0.12, 1.6).reshape(-1).astype(np.float32)
        res = (v_black, priors)
        self._cache[key] = res
        return res

    def select_move(self, game: GoBoard9x9):
        t0 = time.perf_counter()
        if self.mode == "tactical":
            mv = choose_tactical_move(game, self.rng, epsilon=0.12)
            self.total_move_ms += (time.perf_counter() - t0) * 1000.0
            self.n_moves += 1
            return mv

        legal = game.legal_moves(avoid_eyes=True)
        if not legal:
            return -1
        if len(legal) == 1:
            return legal[0]

        root = MCTSNode(None, -1, game.to_play, prior=1.0)
        _, r_priors = self._eval_leaf(game)
        pv = np.array([r_priors[m] for m in legal], dtype=np.float64)
        pv /= pv.sum()
        root.children = [MCTSNode(root, m, -game.to_play, prior=float(p)) for m, p in zip(legal, pv)]

        for _ in range(self.n_sims):
            node = root
            sim_g = game.copy()
            while node.children:
                sqrt_n = math.sqrt(node.visits + 1.0)
                best_sc = -1e9
                best_ch = None
                for ch in node.children:
                    sc = ch.q_value() + self.c_puct * ch.prior * sqrt_n / (1.0 + ch.visits)
                    if sc > best_sc:
                        best_sc = sc
                        best_ch = ch
                node = best_ch
                sim_g.play(node.move)

            if sim_g.passes >= 2 or sim_g.move_count >= 94:
                _, fsc = sim_g.tromp_taylor_ownership_and_score()
                v_black = 1.0 if fsc > 0.0 else 0.0
            else:
                v_black, l_priors = self._eval_leaf(sim_g)
                if node.visits >= 1:
                    lm = sim_g.legal_moves(avoid_eyes=True)
                    if lm:
                        lp = np.array([l_priors[m] for m in lm], dtype=np.float64)
                        lp /= lp.sum()
                        node.children = [MCTSNode(node, m, -sim_g.to_play, prior=float(p)) for m, p in zip(lm, lp)]

            cur = node
            while cur is not None:
                cur.visits += 1
                if cur.parent is not None:
                    val = v_black if cur.parent.to_play == 1 else (1.0 - v_black)
                    cur.value_sum += val
                cur = cur.parent

        best_mv = max(root.children, key=lambda ch: ch.visits).move
        self.total_move_ms += (time.perf_counter() - t0) * 1000.0
        self.n_moves += 1
        return best_mv


def _play_pair_worker(args):
    pair_idx, mode_a, mode_b, n_sims, model_path, amgdf_params, base_seed = args
    torch.set_num_threads(1)
    model = None
    if mode_a == "gofield" or mode_b == "gofield":
        model = GoFieldNet(in_ch=10, hidden=64, use_global_attn=True, n_blocks=3)
        model.load_state_dict(torch.load(model_path, map_location="cpu", weights_only=True))
        model.eval()

    rng_open = random.Random(base_seed + pair_idx * 997)
    base = GoBoard9x9()
    for _ in range(4):
        base.play(choose_tactical_move(base, rng_open, epsilon=0.5))

    ag_a = FastMCTSAgent(mode_a, n_sims=n_sims, model=model, amgdf_params=amgdf_params, seed=base_seed + pair_idx * 17 + 1)
    ag_b = FastMCTSAgent(mode_b, n_sims=n_sims, model=model, amgdf_params=amgdf_params, seed=base_seed + pair_idx * 17 + 2)

    wins_a = 0
    margins = []
    for swap in (0, 1):
        g = base.copy()
        a_color = 1 if swap == 0 else -1
        while g.passes < 2 and g.move_count < 92:
            agent = ag_a if g.to_play == a_color else ag_b
            g.play(agent.select_move(g))
        _, sc_b = g.tromp_taylor_ownership_and_score()
        margin_a = sc_b if a_color == 1 else -sc_b
        margins.append(margin_a)
        if margin_a > 0.0:
            wins_a += 1

    ms_a = ag_a.total_move_ms / max(1, ag_a.n_moves)
    ms_b = ag_b.total_move_ms / max(1, ag_b.n_moves)
    return wins_a, margins, ms_a, ms_b


def wilson_ci(wins: int, total: int, z: float = 1.96):
    p = wins / total
    denom = 1.0 + z * z / total
    center = (p + z * z / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * total)) / total)) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def run_parallel_match(mode_a, mode_b, n_pairs, n_sims, model_path, amgdf_params, seed, n_workers=6):
    tasks = [(i, mode_a, mode_b, n_sims, model_path, amgdf_params, seed) for i in range(n_pairs)]
    wins_a = 0
    margins, ms_as, ms_bs = [], [], []
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for w, mgs, ma, mb in ex.map(_play_pair_worker, tasks):
            wins_a += w
            margins.extend(mgs)
            ms_as.append(ma)
            ms_bs.append(mb)
    total = n_pairs * 2
    return {
        "wins_a": wins_a,
        "total_games": total,
        "win_rate_a": round(wins_a / total, 4),
        "wilson_95ci": wilson_ci(wins_a, total),
        "mean_score_margin_a": round(float(np.mean(margins)), 2),
        "mean_ms_per_move_a": round(float(np.mean(ms_as)), 2),
        "mean_ms_per_move_b": round(float(np.mean(ms_bs)), 2),
    }


def main():
    t_start = time.time()
    set_all_seeds(20261202)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== GoDiff-Spatial Fast Parallel Suite (Device: {device}) ===", flush=True)

    # 1. Burnside verification
    burnside = verify_burnside_3x3_orbits()
    burnside_clean = {k: v for k, v in burnside.items() if not k.endswith("_lookup")}
    print("[1/5] Burnside:", burnside_clean, flush=True)

    # 2. Parallel 300-game dataset (1,500 states)
    t0 = time.time()
    ds = build_or_load_dataset(n_games=300, states_per_game=5, n_rollouts=24, seed=20261202, n_workers=6)
    gids = ds["game_id"]
    train_idx = np.where(gids < 200)[0]
    val_idx = np.where((gids >= 200) & (gids < 250))[0]
    test_idx = np.where(gids >= 250)[0]
    print(f"[2/5] Dataset ready in {time.time()-t0:.1f}s: N={len(gids)} (train={len(train_idx)}, val={len(val_idx)}, test={len(test_idx)})", flush=True)

    # 3. Analytical models
    t0 = time.time()
    feats, bouzy_maps, iso_maps, amgdf_maps = build_feature_tensor_and_baselines(ds)
    analytical_res, fitted = fit_and_eval_analytical_models(ds, feats, bouzy_maps, iso_maps, amgdf_maps, train_idx, test_idx)
    print(f"[3/5] Analytical baselines ({time.time()-t0:.1f}s):", flush=True)
    for k, v in analytical_res.items():
        print(f"  [{k:20s}] own_MAE={v['own_mae']:.4f} acc={v['own_acc']:.4f} sc_MAE={v['score_mae']:.3f} AUROC={v['win_auroc']:.4f}", flush=True)

    # Fit compact 5-feature fast AM-GDF params for MCTS workers (strictly on train_idx!)
    from sklearn.linear_model import Ridge, LogisticRegression
    b_tr = ds["boards"][train_idx].astype(np.float32)
    l_tr = ds["libs"][train_idx]
    x_fast_cell = np.stack([
        b_tr,
        b_tr * (l_tr == 1).astype(np.float32),
        amgdf_maps[train_idx, 0],
        amgdf_maps[train_idx, 1],
        amgdf_maps[train_idx, 2],
    ], axis=-1).reshape(-1, 5)
    reg_fast_cell = Ridge(alpha=10.0).fit(x_fast_cell, ds["gt_own"][train_idx].reshape(-1))
    own_tr_fast = np.clip(reg_fast_cell.predict(x_fast_cell), -1.0, 1.0).reshape(-1, BOARD_SIZE, BOARD_SIZE)
    g_tr_fast = np.column_stack([
        own_tr_fast.sum(axis=(1, 2)),
        amgdf_maps[train_idx, 0].sum(axis=(1, 2)),
        amgdf_maps[train_idx, 1].sum(axis=(1, 2)),
        amgdf_maps[train_idx, 2].sum(axis=(1, 2)),
        ds["to_play"][train_idx],
    ])
    clf_fast_win = LogisticRegression(C=1.0).fit(g_tr_fast, (ds["gt_win"][train_idx] >= 0.5).astype(int))
    amgdf_params = (
        reg_fast_cell.coef_.astype(np.float32),
        float(reg_fast_cell.intercept_),
        clf_fast_win.coef_[0].astype(np.float32),
        float(clf_fast_win.intercept_[0]),
    )

    # 4. 6-variant PyTorch GPU Ablation Suite
    print("[4/5] Training 6-variant GoFieldNet GPU Ablation Suite...", flush=True)
    raw_ch = list(range(0, 7))
    shape_ch = list(range(7, 15))
    amgdf_ch = list(range(15, 18))
    all_ch = raw_ch + shape_ch + amgdf_ch

    ablation_res = {}
    _, ablation_res["CNN_RawOnly"], _ = train_variant(
        "CNN_RawOnly", feats, ds, train_idx, val_idx, test_idx,
        channel_indices=raw_ch, use_global_attn=False, use_d4_tta=False, device=device,
    )
    _, ablation_res["GoField_wo_AMGDF"], _ = train_variant(
        "GoField_wo_AMGDF", feats, ds, train_idx, val_idx, test_idx,
        channel_indices=raw_ch + shape_ch, use_global_attn=True, use_d4_tta=True, device=device,
    )
    diff_model, ablation_res["GoField_Diff_10ch"], (own_diff_te, sc_diff_te, win_diff_te) = train_variant(
        "GoField_Diff_10ch", feats, ds, train_idx, val_idx, test_idx,
        channel_indices=raw_ch + amgdf_ch, use_global_attn=True, use_d4_tta=True, device=device,
    )
    _, ablation_res["GoField_wo_GlobalAttn"], _ = train_variant(
        "GoField_wo_GlobalAttn", feats, ds, train_idx, val_idx, test_idx,
        channel_indices=all_ch, use_global_attn=False, use_d4_tta=True, device=device,
    )
    full_model, ablation_res["GoField_wo_D4TTA"], _ = train_variant(
        "GoField_wo_D4TTA", feats, ds, train_idx, val_idx, test_idx,
        channel_indices=all_ch, use_global_attn=True, use_d4_tta=False, device=device,
    )
    pred_own_full, pred_sc_full, pred_win_full = predict_model(full_model, feats[test_idx], device, use_d4_tta=True)
    gt_own_te = ds["gt_own"][test_idx]
    gt_sc_te = ds["gt_score"][test_idx]
    gt_win_bin = (ds["gt_win"][test_idx] >= 0.5).astype(int)
    decisive = np.abs(gt_own_te) >= 0.25
    pw = np.clip(pred_win_full, 1e-5, 1.0 - 1e-5)
    eq_own_tta, eq_sc_tta = measure_d4_equivariance_error(full_model, feats[test_idx[:24]], device, use_d4_tta=True)
    ablation_res["GoField_Full_18ch"] = {
        "n_params": ablation_res["GoField_wo_D4TTA"]["n_params"],
        "train_sec": ablation_res["GoField_wo_D4TTA"]["train_sec"],
        "own_mae": round(float(np.mean(np.abs(pred_own_full - gt_own_te))), 4),
        "own_acc": round(float(np.mean((pred_own_full[decisive] >= 0) == (gt_own_te[decisive] >= 0))), 4),
        "score_mae": round(float(np.mean(np.abs(pred_sc_full - gt_sc_te))), 3),
        "score_rmse": round(float(np.sqrt(np.mean((pred_sc_full - gt_sc_te) ** 2))), 3),
        "win_auroc": round(float(roc_auc_score(gt_win_bin, pw)), 4),
        "win_brier": round(float(brier_score_loss(gt_win_bin, pw)), 4),
        "d4_equiv_err_own": eq_own_tta,
        "d4_equiv_err_score": eq_sc_tta,
    }
    print(f"  [{'GoField_Full_18ch':26s}] own_MAE={ablation_res['GoField_Full_18ch']['own_mae']:.4f} "
          f"acc={ablation_res['GoField_Full_18ch']['own_acc']:.4f} "
          f"sc_MAE={ablation_res['GoField_Full_18ch']['score_mae']:.3f} "
          f"AUROC={ablation_res['GoField_Full_18ch']['win_auroc']:.4f} eq_err={eq_own_tta:.5f}", flush=True)

    diff_ckpt = OUT_DIR / "gofieldnet_diff_10ch.pt"
    torch.save(diff_model.state_dict(), diff_ckpt)
    torch.save(full_model.state_dict(), OUT_DIR / "gofieldnet_full_18ch.pt")

    # Save test maps & features for instantaneous zero-overlap scientific plotting!
    np.savez_compressed(
        OUT_DIR / "test_artifacts.npz",
        boards=ds["boards"][test_idx],
        libs=ds["libs"][test_idx],
        ply=ds["ply"][test_idx],
        gt_own=gt_own_te,
        gt_score=gt_sc_te,
        gt_win=ds["gt_win"][test_idx],
        bouzy_own=bouzy_maps[test_idx],
        iso_own=iso_maps[test_idx],
        amgdf_scales=amgdf_maps[test_idx],
        amgdf_own=fitted["amgdf_own_test"],
        shapes=feats[test_idx, 7:15],
        net_diff_own=own_diff_te,
        net_diff_score=sc_diff_te,
        net_diff_win=win_diff_te,
        net_full_own=pred_own_full,
    )

    # 5. Parallel Closed-Loop Paired 9x9 PUCT-MCTS Tournament (40 games/matchup = 160 games!)
    print("[5/5] Running Parallel 6-Worker Paired 9x9 PUCT-MCTS Tournament (32 sims/move, 40 games/matchup)...", flush=True)
    t0 = time.time()
    n_pairs = 20  # 40 paired color-swapped games per matchup
    n_sims = 32
    mcts_res = {}
    matchups = [
        ("GoFieldNet_MCTS_vs_Tactical", "gofield", "tactical", 501),
        ("GoFieldNet_MCTS_vs_PureUCT", "gofield", "pure_uct", 502),
        ("AMGDF_MCTS_vs_PureUCT", "am_gdf", "pure_uct", 503),
        ("GoFieldNet_MCTS_vs_AMGDF_MCTS", "gofield", "am_gdf", 504),
    ]
    for m_name, ma, mb, mseed in matchups:
        tm = time.time()
        res = run_parallel_match(ma, mb, n_pairs=n_pairs, n_sims=n_sims, model_path=str(diff_ckpt),
                                 amgdf_params=amgdf_params, seed=mseed, n_workers=6)
        mcts_res[m_name] = res
        print(f"  [{m_name:30s}] win={res['win_rate_a']*100:5.1f}% CI={res['wilson_95ci']} "
              f"margin={res['mean_score_margin_a']:+5.2f} ms=({res['mean_ms_per_move_a']:.1f} vs {res['mean_ms_per_move_b']:.1f}) [{time.time()-tm:.1f}s]", flush=True)

    summary = {
        "device": str(device),
        "dataset": {
            "total_games": 300,
            "total_states": int(len(gids)),
            "train_states": int(len(train_idx)),
            "val_states": int(len(val_idx)),
            "test_states": int(len(test_idx)),
            "mc_rollouts_per_state": 24,
            "komi": KOMI,
        },
        "burnside_3x3_orbits": burnside_clean,
        "analytical_baselines": analytical_res,
        "neural_ablation_suite": ablation_res,
        "closed_loop_mcts_tournament": {
            "sims_per_move": n_sims,
            "paired_games_per_matchup": n_pairs * 2,
            "leaf_eval_mode": "Pure value + boundary-uncertainty PUCT prior (0 rollouts for AM-GDF & GoFieldNet)",
            "results": mcts_res,
        },
        "total_runtime_sec": round(time.time() - t_start, 2),
    }

    with open(OUT_DIR / "godiff_results.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"=== PROJECT 2 COMPLETE in {summary['total_runtime_sec']:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
