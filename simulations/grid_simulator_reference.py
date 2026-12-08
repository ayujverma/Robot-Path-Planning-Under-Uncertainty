"""
Grid Path-Planning Simulator matching CS 388D Final Paper (main.tex).

Implements:
- 4-connected N x N grid with static obstacles (0 = free, 1 = wall)
- Sensing window: unobstructed L1 ball W(x) or Liang-Barsky Line-of-Sight W_tilde(x) ("leaky corners")
- LRU memory buffer of capacity M (K_t = visible_window(x_t) U Buf_{t-1})
- beta-planner template: Naive (beta=0), Greedy (beta=|V|), WindowGuard, WindowGuard-LB, AdaptiveGuard
- GridBug1 fallback (exact crack transitions + GO/FOLLOW)
- Rejection sampling with BFS for Reach-conditioned random maps
"""

from __future__ import annotations
from collections import deque, OrderedDict
import heapq
import math
import random
from dataclasses import dataclass, field
from typing import List, Tuple, Optional, Dict, Set

# Fixed tie-breaking direction order: N, S, W, E
DIRS: Tuple[Tuple[int, int], ...] = ((-1, 0), (1, 0), (0, -1), (0, 1))


def bfs_dist(grid: List[List[int]], start: Tuple[int, int], goal: Tuple[int, int]) -> int:
    """True shortest-path distance d_F(start, goal), or -1 if unreachable."""
    N = len(grid)
    if grid[start[0]][start[1]] or grid[goal[0]][goal[1]]:
        return -1
    if start == goal:
        return 0
    dist = [[-1] * N for _ in range(N)]
    dist[start[0]][start[1]] = 0
    q = deque([start])
    while q:
        r, c = q.popleft()
        d = dist[r][c] + 1
        for dr, dc in DIRS:
            nr, nc = r + dr, c + dc
            if 0 <= nr < N and 0 <= nc < N and grid[nr][nc] == 0 and dist[nr][nc] == -1:
                if (nr, nc) == goal:
                    return d
                dist[nr][nc] = d
                q.append((nr, nc))
    return -1


def bfs_shortest_path(grid: List[List[int]], start: Tuple[int, int], goal: Tuple[int, int]) -> List[Tuple[int, int]]:
    """Return one true shortest path from start to goal (for visualization)."""
    N = len(grid)
    parent: Dict[Tuple[int, int], Optional[Tuple[int, int]]] = {start: None}
    q = deque([start])
    while q:
        r, c = q.popleft()
        if (r, c) == goal:
            path = []
            cur: Optional[Tuple[int, int]] = goal
            while cur is not None:
                path.append(cur)
                cur = parent[cur]
            return list(reversed(path))
        for dr, dc in DIRS:
            nr, nc = r + dr, c + dc
            if 0 <= nr < N and 0 <= nc < N and grid[nr][nc] == 0 and (nr, nc) not in parent:
                parent[(nr, nc)] = (r, c)
                q.append((nr, nc))
    return []


def sample_reachable_map(
    N: int,
    rho: float,
    rng: random.Random,
    s: Tuple[int, int] = (0, 0),
    g: Optional[Tuple[int, int]] = None,
) -> Tuple[List[List[int]], int]:
    """Rejection-sample an N x N map with i.i.d. wall prob rho conditioned on Reach(s, g)."""
    if g is None:
        g = (N - 1, N - 1)
    while True:
        grid = [[1 if rng.random() < rho else 0 for _ in range(N)] for _ in range(N)]
        grid[s[0]][s[1]] = 0
        grid[g[0]][g[1]] = 0
        opt = bfs_dist(grid, s, g)
        if opt >= 0:
            return grid, opt


def seg_hits_open_square(p: Tuple[int, int], q: Tuple[int, int], c: Tuple[int, int]) -> bool:
    """Liang-Barsky test: does open segment p->q meet open unit square centered at c?"""
    x0, y0 = p
    dx, dy = q[0] - x0, q[1] - y0
    t0, t1 = 0.0, 1.0
    for pk, qk in (
        (-dx, x0 - (c[0] - 0.5)),
        (dx, (c[0] + 0.5) - x0),
        (-dy, y0 - (c[1] - 0.5)),
        (dy, (c[1] + 0.5) - y0),
    ):
        if pk == 0:
            if qk <= 0:
                return False
        else:
            r = qk / pk
            if pk < 0:
                if r > t0:
                    t0 = r
            else:
                if r < t1:
                    t1 = r
            if t1 - t0 <= 1e-12:
                return False
    return t1 - t0 > 1e-12


def get_window(grid: List[List[int]], x: Tuple[int, int], n: int, los: bool) -> List[Tuple[int, int]]:
    """Return list of cells in W(x) or W_tilde(x) (if los=True)."""
    N = len(grid)
    cells: List[Tuple[int, int]] = []
    r0, c0 = x
    for i in range(max(0, r0 - n), min(N, r0 + n + 1)):
        rem = n - abs(i - r0)
        for j in range(max(0, c0 - rem), min(N, c0 + rem + 1)):
            cells.append((i, j))
    if not los:
        return cells
    obst = [c for c in cells if grid[c[0]][c[1]] == 1]
    vis: List[Tuple[int, int]] = []
    for u in cells:
        if u == x:
            vis.append(u)
            continue
        min_r = min(r0, u[0]) - 1
        max_r = max(r0, u[0]) + 1
        min_c = min(c0, u[1]) - 1
        max_c = max(c0, u[1]) + 1
        blocked = False
        for c in obst:
            if c != u and min_r <= c[0] <= max_r and min_c <= c[1] <= max_c:
                if seg_hits_open_square(x, u, c):
                    blocked = True
                    break
        if not blocked:
            vis.append(u)
    return vis


def plan_beta_step(
    N: int,
    x: Tuple[int, int],
    g: Tuple[int, int],
    known: Dict[Tuple[int, int], int],
    pred: List[List[int]],
    beta: float,
) -> Tuple[Tuple[int, int], float]:
    """
    Compute cost-to-go Phi^beta_t from g backwards and pick optimal neighbor of x.
    Returns (next_cell, Phi^beta_t(x)).
    """
    INF = 1e18
    dist = [[INF] * N for _ in range(N)]
    dist[g[0]][g[1]] = 0.0
    pq: List[Tuple[float, int, int]] = [(0.0, g[0], g[1])]

    # Precompute cell entering costs
    cost = [[1.0] * N for _ in range(N)]
    for r in range(N):
        for c in range(N):
            kv = known.get((r, c))
            if kv is not None:
                cost[r][c] = INF if kv == 1 else 1.0
            else:
                cost[r][c] = (1.0 + beta) if pred[r][c] == 1 else 1.0

    # Backwards Dijkstra from g: dist[u] = min_{v in N(u)} (cost[v] + dist[v])
    while pq:
        d, vr, vc = heapq.heappop(pq)
        if d > dist[vr][vc]:
            continue
        if (vr, vc) == x:
            # Once x is popped, all neighbors with smaller/equal f are settled
            pass
        step_cost = cost[vr][vc]
        if step_cost >= INF:
            continue
        nd = d + step_cost
        for dr, dc in DIRS:
            ur, uc = vr + dr, vc + dc
            if 0 <= ur < N and 0 <= uc < N:
                if nd < dist[ur][uc]:
                    dist[ur][uc] = nd
                    heapq.heappush(pq, (nd, ur, uc))

    best_u = None
    best_val = INF
    for dr, dc in DIRS:
        ur, uc = x[0] + dr, x[1] + dc
        if 0 <= ur < N and 0 <= uc < N:
            val = cost[ur][uc] + dist[ur][uc]
            if val < best_val - 1e-12:
                best_val = val
                best_u = (ur, uc)
    if best_u is None:
        raise RuntimeError(f"No valid move from {x} (known walls surround robot?)")
    return best_u, dist[x[0]][x[1]]


def run_gridbug1(
    grid: List[List[int]],
    start: Tuple[int, int],
    goal: Tuple[int, int],
    horizon: int,
    steps_already: int = 0,
    trace_list: Optional[List[Tuple[int, int]]] = None,
) -> Tuple[int, bool]:
    """
    Exact GridBug1 fallback from Algorithm 5 in main.tex.
    Returns (total_moves_including_steps_already, arrived).
    """
    N = len(grid)
    x = start
    t = steps_already
    if x == goal:
        return t, True

    def is_blocked(cell: Tuple[int, int]) -> bool:
        r, c = cell
        return not (0 <= r < N and 0 <= c < N) or grid[r][c] == 1

    def l1(a: Tuple[int, int], b: Tuple[int, int]) -> int:
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    def right(d: Tuple[int, int]) -> Tuple[int, int]:
        return (d[1], -d[0])

    def step_to(nx: Tuple[int, int]) -> bool:
        nonlocal x, t
        x = nx
        t += 1
        if trace_list is not None:
            trace_list.append(x)
        return x == goal or t >= horizon

    while t < horizon and x != goal:
        # GO mode: try neighbor reducing L1 distance to goal, larger gap axis first
        dr_tot = goal[0] - x[0]
        dc_tot = goal[1] - x[1]
        cands: List[Tuple[int, int]] = []
        r_dir = (1 if dr_tot > 0 else -1, 0) if dr_tot != 0 else None
        c_dir = (0, 1 if dc_tot > 0 else -1) if dc_tot != 0 else None
        if abs(dr_tot) >= abs(dc_tot):
            if r_dir:
                cands.append(r_dir)
            if c_dir:
                cands.append(c_dir)
        else:
            if c_dir:
                cands.append(c_dir)
            if r_dir:
                cands.append(r_dir)

        moved = False
        hit_dir = None
        for d in cands:
            nx = (x[0] + d[0], x[1] + d[1])
            if not is_blocked(nx):
                if step_to(nx):
                    return t, (x == goal)
                moved = True
                break
            elif hit_dir is None:
                hit_dir = d

        if moved:
            continue

        # FOLLOW mode starting at crack e0 = (x, hit_dir)
        assert hit_dir is not None
        e0 = (x, hit_dir)
        cur_x, cur_l = e0
        loop_cells: List[Tuple[int, int]] = [cur_x]
        best_dist = l1(cur_x, goal)
        best_idx = 0
        P = 0

        while t < horizon:
            h = right(cur_l)
            a = (cur_x[0] + h[0], cur_x[1] + h[1])
            if is_blocked(a):
                nxt_e = (cur_x, h)
            else:
                if step_to(a):
                    return t, (x == goal)
                P += 1
                loop_cells.append(a)
                da = l1(a, goal)
                if da < best_dist:
                    best_dist = da
                    best_idx = P
                d_cell = (a[0] + cur_l[0], a[1] + cur_l[1])
                if is_blocked(d_cell):
                    nxt_e = (a, cur_l)
                else:
                    if step_to(d_cell):
                        return t, (x == goal)
                    P += 1
                    loop_cells.append(d_cell)
                    dd = l1(d_cell, goal)
                    if dd < best_dist:
                        best_dist = dd
                        best_idx = P
                    nxt_e = (d_cell, (-h[0], -h[1]))

            cur_x, cur_l = nxt_e
            if nxt_e == e0:
                break

        if t >= horizon or x == goal:
            return t, (x == goal)

        # Return to leave point L along the shorter arc of the loop
        if best_idx > 0:
            if best_idx <= P - best_idx:
                arc = loop_cells[1 : best_idx + 1]
            else:
                arc = list(reversed(loop_cells[best_idx:P]))
            for cell in arc:
                if step_to(cell):
                    return t, (x == goal)

    return t, (x == goal)


@dataclass
class RunResult:
    steps: int
    arrived: bool
    switched_at: Optional[int] = None
    loop_detected: bool = False
    path: List[Tuple[int, int]] = field(default_factory=list)
    windows: List[List[Tuple[int, int]]] = field(default_factory=list)
    memories: List[List[Tuple[int, int]]] = field(default_factory=list)


def simulate_run(
    grid: List[List[int]],
    s: Tuple[int, int],
    g: Tuple[int, int],
    n: int,
    M: int,
    los: bool,
    algo: str,
    eps: float = 0.0,
    rng: Optional[random.Random] = None,
    beta: Optional[float] = None,
    lam: float = 0.5,
    beta_max: Optional[float] = None,
    eps_ref: float = 0.2,
    lam0: float = 0.4,
    lam_max: float = 0.6,
    pred_fn=None,
    horizon: Optional[int] = None,
    record_trace: bool = False,
) -> RunResult:
    """
    Reference Python simulator for all 5 algorithms:
    algo in {'naive', 'greedy', 'wg', 'wg_lb', 'ag'}
    """
    N = len(grid)
    V = N * N
    if horizon is None:
        horizon = 6 * V
    if beta is None:
        beta = float(V)
    if beta_max is None:
        beta_max = float(V)
    if rng is None:
        rng = random.Random(0)

    x = s
    buf: "OrderedDict[Tuple[int, int], int]" = OrderedDict()
    theta_prev = 1.0
    L_hat: Optional[float] = None
    h0: Optional[float] = None

    seen_states: Set[Tuple[Tuple[int, int], Tuple[Tuple[int, int], ...]]] = set()
    path = [x] if record_trace else []
    windows = []
    memories = []

    for t in range(horizon):
        if x == g:
            return RunResult(steps=t, arrived=True, path=path, windows=windows, memories=memories)

        vis = get_window(grid, x, n, los)
        vis_set = set(vis)

        # S_t = Buf_{t-1} \ W_tilde(x_t)
        S_t = [cell for cell in buf.keys() if cell not in vis_set]
        known: Dict[Tuple[int, int], int] = {cell: val for cell, val in buf.items()}
        for cell in vis:
            known[cell] = grid[cell[0]][cell[1]]

        if record_trace:
            windows.append(vis)
            memories.append(list(buf.keys()))

        # Loop detection for deterministic Naive (eps == 0 or algo == 'naive')
        if algo == "naive":
            state_key = (x, tuple(buf.keys()))
            if state_key in seen_states:
                return RunResult(steps=horizon, arrived=False, loop_detected=True, path=path, windows=windows, memories=memories)
            seen_states.add(state_key)

        # Generate prediction A_hat_t
        if algo == "naive":
            pred = [[0] * N for _ in range(N)]
        elif pred_fn is not None:
            pred = pred_fn(t, x, grid)
        elif eps == 0.0:
            pred = grid
        else:
            pred = [
                [(1 - grid[r][c]) if rng.random() < eps else grid[r][c] for c in range(N)]
                for r in range(N)
            ]

        # Determine active beta_t and budget tau_t
        if algo == "naive":
            beta_t = 0.0
            tau_t = float("inf")
        elif algo == "greedy":
            beta_t = float(V)
            tau_t = float("inf")
        elif algo == "wg":
            beta_t = beta
            if L_hat is None:
                _, L_hat = plan_beta_step(N, x, g, known, pred, beta)
            tau_t = float("inf") if lam >= 1.0 else L_hat / (1.0 - lam)
        elif algo == "wg_lb":
            beta_t = beta
            if h0 is None:
                _, h0 = plan_beta_step(N, x, g, known, pred, 0.0)
            tau_t = float("inf") if lam >= 1.0 else h0 / (1.0 - lam)
        elif algo == "ag":
            if len(S_t) > 0:
                err_cnt = sum(1 for (r, c) in S_t if pred[r][c] != grid[r][c])
                eps_hat = err_cnt / len(S_t)
                theta_t = max(1.0 - eps_hat / eps_ref, 0.0)
            else:
                theta_t = theta_prev
            theta_prev = theta_t
            beta_t = beta_max * theta_t
            lam_t = min(lam_max, lam0 * (0.5 + theta_t))
            if L_hat is None:
                _, L_hat = plan_beta_step(N, x, g, known, pred, beta_max)
            tau_t = L_hat / (1.0 - lam_t)
        else:
            raise ValueError(f"Unknown algo: {algo}")

        # Budget switch check
        if t >= tau_t:
            bug_trace: Optional[List[Tuple[int, int]]] = [] if record_trace else None
            tot_steps, arrived = run_gridbug1(grid, x, g, horizon=horizon, steps_already=t, trace_list=bug_trace)
            if record_trace and bug_trace is not None:
                path.extend(bug_trace)
                # Fill dummy windows/memories for GridBug1 steps if needed
                for cell in bug_trace:
                    windows.append(get_window(grid, cell, n, los))
                    memories.append([])
            return RunResult(
                steps=tot_steps,
                arrived=arrived,
                switched_at=t,
                path=path,
                windows=windows,
                memories=memories,
            )

        # Take beta-planner step
        next_x, _ = plan_beta_step(N, x, g, known, pred, beta_t)

        # Update LRU buffer with cells observed at step t
        if M > 0:
            for cell in vis:
                if cell in buf:
                    buf.move_to_end(cell)
                else:
                    buf[cell] = grid[cell[0]][cell[1]]
                    if len(buf) > M:
                        buf.popitem(last=False)

        x = next_x
        if record_trace:
            path.append(x)

    return RunResult(steps=horizon, arrived=(x == g), path=path, windows=windows, memories=memories)
