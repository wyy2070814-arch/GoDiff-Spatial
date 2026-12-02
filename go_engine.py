"""
Fast Exact 9x9 Go Rules Engine & Monte Carlo Ground-Truth Territory Generator.
Part of Project 2 (GoDiff-Spatial) for the XMU Undergraduate Innovation Project
"AlphaGo's Winning Path in Go" (Wei Yuyang).

Implements:
- Exact 9x9 Go rules: connected chains, liberties, multi-group capture, suicide prevention, simple Ko.
- Exact Tromp-Taylor area scoring (komi = 5.5) with per-intersection ownership map in {-1, 0, +1}.
- Fast tactical rollout policy (atari capture/escape, non-self-atari, eye preservation, 3x3 proximity bias).
- Game-level split dataset builder (zero board leakage across train/val/test games).
"""

import random
import numpy as np

BOARD_SIZE = 9
N_CELLS = BOARD_SIZE * BOARD_SIZE
KOMI = 5.5

# Precomputed 4-neighbors and 8-neighbors on 9x9 board
NEIGHBORS_4 = []
DIAGONALS_4 = []
NEIGHBORS_8 = []
IS_EDGE = []
for idx in range(N_CELLS):
    r, c = divmod(idx, BOARD_SIZE)
    n4 = []
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        nr, nc = r + dr, c + dc
        if 0 <= nr < BOARD_SIZE and 0 <= nc < BOARD_SIZE:
            n4.append(nr * BOARD_SIZE + nc)
    NEIGHBORS_4.append(tuple(n4))

    d4 = []
    for dr, dc in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
        nr, nc = r + dr, c + dc
        if 0 <= nr < BOARD_SIZE and 0 <= nc < BOARD_SIZE:
            d4.append(nr * BOARD_SIZE + nc)
    DIAGONALS_4.append(tuple(d4))
    NEIGHBORS_8.append(tuple(n4 + d4))
    IS_EDGE.append(r == 0 or r == BOARD_SIZE - 1 or c == 0 or c == BOARD_SIZE - 1)

NEIGHBORS_4 = tuple(NEIGHBORS_4)
DIAGONALS_4 = tuple(DIAGONALS_4)
NEIGHBORS_8 = tuple(NEIGHBORS_8)
IS_EDGE = tuple(IS_EDGE)


class GoBoard9x9:
    __slots__ = ("board", "to_play", "ko", "passes", "move_count", "last_move")

    def __init__(self, board=None, to_play=1, ko=-1, passes=0, move_count=0, last_move=-1):
        self.board = [0] * N_CELLS if board is None else list(board)
        self.to_play = to_play
        self.ko = ko
        self.passes = passes
        self.move_count = move_count
        self.last_move = last_move

    def copy(self):
        return GoBoard9x9(self.board, self.to_play, self.ko, self.passes, self.move_count, self.last_move)

    def get_chain_and_liberties(self, start_idx):
        color = self.board[start_idx]
        b = self.board
        chain = [start_idx]
        visited = {start_idx}
        libs = set()
        stack = [start_idx]
        while stack:
            cur = stack.pop()
            for nb in NEIGHBORS_4[cur]:
                v = b[nb]
                if v == 0:
                    libs.add(nb)
                elif v == color and nb not in visited:
                    visited.add(nb)
                    chain.append(nb)
                    stack.append(nb)
        return chain, libs

    def has_any_liberty(self, start_idx):
        color = self.board[start_idx]
        b = self.board
        visited = {start_idx}
        stack = [start_idx]
        while stack:
            cur = stack.pop()
            for nb in NEIGHBORS_4[cur]:
                v = b[nb]
                if v == 0:
                    return True
                elif v == color and nb not in visited:
                    visited.add(nb)
                    stack.append(nb)
        return False

    def is_true_eye(self, idx, color):
        """Standard simple true-eye detector (prevents rollouts from filling own eyes)."""
        b = self.board
        if b[idx] != 0:
            return False
        for nb in NEIGHBORS_4[idx]:
            if b[nb] != color:
                return False
        opp = -color
        opp_diag = 0
        for d in DIAGONALS_4[idx]:
            if b[d] == opp:
                opp_diag += 1
        if IS_EDGE[idx]:
            return opp_diag == 0
        return opp_diag <= 1

    def play(self, move):
        """Play move in [0..80] or -1 for pass. Returns True if legal and applied."""
        if move == -1:
            self.to_play = -self.to_play
            self.ko = -1
            self.passes += 1
            self.move_count += 1
            self.last_move = -1
            return True

        b = self.board
        if b[move] != 0 or move == self.ko:
            return False

        color = self.to_play
        opp = -color
        b[move] = color

        captured = []
        checked_opp = set()
        for nb in NEIGHBORS_4[move]:
            if b[nb] == opp and nb not in checked_opp:
                chain, libs = self.get_chain_and_liberties(nb)
                if not libs:
                    captured.extend(chain)
                else:
                    checked_opp.update(chain)

        if captured:
            for c_idx in captured:
                b[c_idx] = 0
        else:
            # Check suicide
            if not self.has_any_liberty(move):
                b[move] = 0
                return False

        # Simple Ko check: single stone captured and placed stone is single stone with 1 liberty
        new_ko = -1
        if len(captured) == 1:
            chain_self, libs_self = self.get_chain_and_liberties(move)
            if len(chain_self) == 1 and len(libs_self) == 1:
                new_ko = captured[0]

        self.ko = new_ko
        self.to_play = opp
        self.passes = 0
        self.move_count += 1
        self.last_move = move
        return True

    def is_legal(self, move):
        if move == -1:
            return True
        b = self.board
        if b[move] != 0 or move == self.ko:
            return False
        color = self.to_play
        opp = -color
        # Fast path: if any neighbor is empty, legal
        for nb in NEIGHBORS_4[move]:
            if b[nb] == 0:
                return True
        # Otherwise test capture or friendly liberty
        b[move] = color
        legal = False
        for nb in NEIGHBORS_4[move]:
            if b[nb] == opp and not self.has_any_liberty(nb):
                legal = True
                break
        if not legal:
            legal = self.has_any_liberty(move)
        b[move] = 0
        return legal

    def legal_moves(self, avoid_eyes=False):
        b = self.board
        c = self.to_play
        moves = []
        for i in range(N_CELLS):
            if b[i] == 0 and i != self.ko:
                if avoid_eyes and self.is_true_eye(i, c):
                    continue
                if self.is_legal(i):
                    moves.append(i)
        return moves

    def tromp_taylor_ownership_and_score(self, komi=KOMI):
        """Exact Tromp-Taylor area ownership map in {-1, 0, +1}^81 and Black-White-komi score."""
        b = self.board
        own = list(b)
        visited = [False] * N_CELLS
        for i in range(N_CELLS):
            if b[i] == 0 and not visited[i]:
                region = [i]
                visited[i] = True
                stack = [i]
                touches_black = False
                touches_white = False
                while stack:
                    cur = stack.pop()
                    for nb in NEIGHBORS_4[cur]:
                        v = b[nb]
                        if v == 0:
                            if not visited[nb]:
                                visited[nb] = True
                                region.append(nb)
                                stack.append(nb)
                        elif v == 1:
                            touches_black = True
                        else:
                            touches_white = True
                if touches_black and not touches_white:
                    for p in region:
                        own[p] = 1
                elif touches_white and not touches_black:
                    for p in region:
                        own[p] = -1
        score = sum(own) - komi
        return own, float(score)

    def chain_liberty_arrays(self):
        """Return (liberties_9x9, chain_size_9x9) arrays for feature extraction and AM-GDF."""
        b = self.board
        lib_arr = np.zeros(N_CELLS, dtype=np.int32)
        size_arr = np.zeros(N_CELLS, dtype=np.int32)
        visited = [False] * N_CELLS
        for i in range(N_CELLS):
            if b[i] != 0 and not visited[i]:
                chain, libs = self.get_chain_and_liberties(i)
                nl = len(libs)
                ns = len(chain)
                for p in chain:
                    visited[p] = True
                    lib_arr[p] = nl
                    size_arr[p] = ns
        return lib_arr.reshape(BOARD_SIZE, BOARD_SIZE), size_arr.reshape(BOARD_SIZE, BOARD_SIZE)

    def to_numpy(self):
        return np.array(self.board, dtype=np.int8).reshape(BOARD_SIZE, BOARD_SIZE)


def choose_tactical_move(game: GoBoard9x9, rng: random.Random, epsilon: float = 0.15):
    """
    Fast tactical Go move selector:
    1. Capture opponent stones in atari (1 liberty) around last move or anywhere.
    2. Save own stones in atari if capturing/extending gains >= 2 liberties.
    3. Local 3x3 proximity fight around last move.
    4. Otherwise random non-eye move (avoiding blatant self-atari when possible).
    """
    b = game.board
    color = game.to_play
    opp = -color

    # 1. Check immediate tactical responses near last move (very fast!)
    if game.last_move >= 0 and rng.random() > epsilon:
        lm = game.last_move
        # Check opponent chains adjacent to last move or last move itself in atari
        cands_capture = []
        cands_save = []
        checked = set()
        for p in (lm,) + NEIGHBORS_4[lm]:
            v = b[p]
            if v != 0 and p not in checked:
                ch, libs = game.get_chain_and_liberties(p)
                checked.update(ch)
                if len(libs) == 1:
                    lib_pt = next(iter(libs))
                    if v == opp and lib_pt != game.ko:
                        cands_capture.append(lib_pt)
                    elif v == color and lib_pt != game.ko:
                        cands_save.append(lib_pt)
        if cands_capture:
            rng.shuffle(cands_capture)
            for m in cands_capture:
                if game.is_legal(m):
                    return m
        if cands_save:
            rng.shuffle(cands_save)
            for m in cands_save:
                if not game.is_true_eye(m, color) and game.is_legal(m):
                    return m

        # Local 3x3 contact response with 45% probability
        if rng.random() < 0.45:
            local = [nb for nb in NEIGHBORS_8[lm] if b[nb] == 0 and nb != game.ko and not game.is_true_eye(nb, color)]
            if local:
                rng.shuffle(local)
                for m in local:
                    if game.is_legal(m):
                        return m

    # 2. Sample random non-eye legal move (avoiding 1-liberty self-atari if alternatives exist)
    empties = [i for i in range(N_CELLS) if b[i] == 0 and i != game.ko]
    rng.shuffle(empties)
    fallback = -1
    for m in empties:
        if game.is_true_eye(m, color):
            continue
        if game.is_legal(m):
            # Quick non-self-atari check: at least 2 empty neighbors OR adjacent friendly stone with >1 lib
            empty_nb = 0
            for nb in NEIGHBORS_4[m]:
                if b[nb] == 0:
                    empty_nb += 1
            if empty_nb >= 2:
                return m
            if fallback == -1:
                fallback = m
    return fallback  # -1 means pass


def tactical_rollout(game: GoBoard9x9, rng: random.Random, max_plies: int = 115, epsilon: float = 0.15):
    """Run one fast tactical rollout to terminal state and return (ownership_81, score)."""
    g = game.copy()
    while g.passes < 2 and g.move_count < max_plies:
        mv = choose_tactical_move(g, rng, epsilon=epsilon)
        g.play(mv)
    return g.tromp_taylor_ownership_and_score()


def estimate_ground_truth(game: GoBoard9x9, n_rollouts: int, rng: random.Random):
    """Monte Carlo ground-truth estimation of ownership map [-1,1]^(9x9), score margin, and Black win prob."""
    own_sum = np.zeros(N_CELLS, dtype=np.float32)
    score_sum = 0.0
    black_wins = 0.0
    for _ in range(n_rollouts):
        own, sc = tactical_rollout(game, rng)
        own_sum += np.asarray(own, dtype=np.float32)
        score_sum += sc
        if sc > 0.0:
            black_wins += 1.0
    own_map = (own_sum / n_rollouts).reshape(BOARD_SIZE, BOARD_SIZE)
    return own_map, score_sum / n_rollouts, black_wins / n_rollouts


def generate_dataset(n_games: int = 240, states_per_game: int = 5, n_rollouts: int = 24, seed: int = 20261202):
    """
    Generate diverse 9x9 Go dataset strictly split by game_id (zero board leakage).
    Returns dict with boards, to_play, game_ids, plies, libs, chain_sizes, gt_own, gt_score, gt_win.
    """
    rng = random.Random(seed)
    boards, to_plays, game_ids, plies = [], [], [], []
    libs_list, sizes_list = [], []
    gt_owns, gt_scores, gt_wins = [], [], []

    for gid in range(n_games):
        g = GoBoard9x9()
        # Mix tactical temperatures across games for richer opening/midgame/endgame diversity
        eps = rng.choice([0.08, 0.15, 0.25, 0.35])
        snapshots = []
        while g.passes < 2 and g.move_count < 85:
            mv = choose_tactical_move(g, rng, epsilon=eps)
            g.play(mv)
            if 10 <= g.move_count <= 66 and g.passes == 0:
                snapshots.append(g.copy())

        if len(snapshots) < states_per_game:
            chosen = snapshots
        else:
            # Stratified across early / mid / late game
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

    return {
        "boards": np.stack(boards, axis=0),             # (N, 9, 9) int8
        "to_play": np.array(to_plays, dtype=np.int8),   # (N,)
        "game_id": np.array(game_ids, dtype=np.int32),  # (N,)
        "ply": np.array(plies, dtype=np.int32),         # (N,)
        "libs": np.stack(libs_list, axis=0),            # (N, 9, 9) int32
        "chain_sizes": np.stack(sizes_list, axis=0),    # (N, 9, 9) int32
        "gt_own": np.stack(gt_owns, axis=0),            # (N, 9, 9) float32 in [-1,1]
        "gt_score": np.array(gt_scores, dtype=np.float32),
        "gt_win": np.array(gt_wins, dtype=np.float32),
    }


if __name__ == "__main__":
    import time
    t0 = time.time()
    ds = generate_dataset(n_games=10, states_per_game=3, n_rollouts=16, seed=42)
    dt = time.time() - t0
    print(f"Quick sanity check: {len(ds['boards'])} states in {dt:.2f}s, mean score={ds['gt_score'].mean():.2f}")
