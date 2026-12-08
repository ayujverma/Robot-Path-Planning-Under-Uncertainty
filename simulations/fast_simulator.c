/*
 * Fast C simulation kernel for CS 388D Final Paper experiments.
 * Mirrors simulations/sim_core.py 1-to-1 for speed across 1,000-map sweeps.
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define MAXN 40
#define MAXV (MAXN * MAXN)
#define INF_COST 1e15

/* Fixed tie-breaking order: N (-1,0), S (1,0), W (0,-1), E (0,1) */
static const int DR[4] = {-1, 1, 0, 0};
static const int DC[4] = {0, 0, -1, 1};

static inline uint64_t splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static inline double rand_uniform(uint64_t *state) {
    return (double)(splitmix64(state) >> 11) * (1.0 / 9007199254740992.0);
}

/* BFS shortest distance from s to g on grid (N x N), -1 if unreachable */
int bfs_dist_c(int N, const uint8_t *grid, int sr, int sc, int gr, int gc) {
    if (grid[sr * N + sc] || grid[gr * N + gc]) return -1;
    if (sr == gr && sc == gc) return 0;
    int dist[MAXV];
    int q[MAXV];
    int V = N * N;
    for (int i = 0; i < V; i++) dist[i] = -1;
    int head = 0, tail = 0;
    int s_idx = sr * N + sc;
    int g_idx = gr * N + gc;
    dist[s_idx] = 0;
    q[tail++] = s_idx;
    while (head < tail) {
        int cur = q[head++];
        int r = cur / N, c = cur % N;
        int d = dist[cur] + 1;
        for (int k = 0; k < 4; k++) {
            int nr = r + DR[k], nc = c + DC[k];
            if (nr >= 0 && nr < N && nc >= 0 && nc < N) {
                int ni = nr * N + nc;
                if (!grid[ni] && dist[ni] == -1) {
                    if (ni == g_idx) return d;
                    dist[ni] = d;
                    q[tail++] = ni;
                }
            }
        }
    }
    return -1;
}

/* Sample a reachable N x N map via rejection sampling; returns OPT */
int sample_reachable_map_c(int N, double rho, uint64_t *rng, int sr, int sc, int gr, int gc, uint8_t *out_grid) {
    int V = N * N;
    while (1) {
        for (int i = 0; i < V; i++) {
            out_grid[i] = (rand_uniform(rng) < rho) ? 1 : 0;
        }
        out_grid[sr * N + sc] = 0;
        out_grid[gr * N + gc] = 0;
        int opt = bfs_dist_c(N, out_grid, sr, sc, gr, gc);
        if (opt >= 0) return opt;
    }
}

/* Liang-Barsky open-interior square test */
static inline int seg_hits_open_square_c(int px, int py, int qx, int qy, int cx, int cy) {
    double x0 = (double)px, y0 = (double)py;
    double dx = (double)(qx - px), dy = (double)(qy - py);
    double t0 = 0.0, t1 = 1.0;
    double pks[4] = {-dx, dx, -dy, dy};
    double qks[4] = {
        x0 - ((double)cx - 0.5),
        ((double)cx + 0.5) - x0,
        y0 - ((double)cy - 0.5),
        ((double)cy + 0.5) - y0
    };
    for (int k = 0; k < 4; k++) {
        double pk = pks[k], qk = qks[k];
        if (pk == 0.0) {
            if (qk <= 0.0) return 0;
        } else {
            double r = qk / pk;
            if (pk < 0.0) {
                if (r > t0) t0 = r;
            } else {
                if (r < t1) t1 = r;
            }
            if (t1 - t0 <= 1e-12) return 0;
        }
    }
    return (t1 - t0 > 1e-12) ? 1 : 0;
}

static int compute_window(int N, const uint8_t *grid, int xr, int xc, int n, int los, int *vis_out) {
    int cells[MAXV];
    int n_cells = 0;
    int r_lo = xr - n; if (r_lo < 0) r_lo = 0;
    int r_hi = xr + n; if (r_hi >= N) r_hi = N - 1;
    for (int i = r_lo; i <= r_hi; i++) {
        int rem = n - abs(i - xr);
        int c_lo = xc - rem; if (c_lo < 0) c_lo = 0;
        int c_hi = xc + rem; if (c_hi >= N) c_hi = N - 1;
        for (int j = c_lo; j <= c_hi; j++) {
            cells[n_cells++] = i * N + j;
        }
    }
    if (!los) {
        memcpy(vis_out, cells, (size_t)n_cells * sizeof(int));
        return n_cells;
    }
    int obst[MAXV];
    int n_obst = 0;
    for (int i = 0; i < n_cells; i++) {
        int idx = cells[i];
        if (grid[idx]) obst[n_obst++] = idx;
    }
    int n_vis = 0;
    for (int i = 0; i < n_cells; i++) {
        int u = cells[i];
        int ur = u / N, uc = u % N;
        if (ur == xr && uc == xc) {
            vis_out[n_vis++] = u;
            continue;
        }
        int min_r = (xr < ur ? xr : ur) - 1;
        int max_r = (xr > ur ? xr : ur) + 1;
        int min_c = (xc < uc ? xc : uc) - 1;
        int max_c = (xc > uc ? xc : uc) + 1;
        int blocked = 0;
        for (int j = 0; j < n_obst; j++) {
            int c = obst[j];
            if (c == u) continue;
            int cr = c / N, cc = c % N;
            if (cr >= min_r && cr <= max_r && cc >= min_c && cc <= max_c) {
                if (seg_hits_open_square_c(xr, xc, ur, uc, cr, cc)) {
                    blocked = 1;
                    break;
                }
            }
        }
        if (!blocked) vis_out[n_vis++] = u;
    }
    return n_vis;
}

/* Min-heap for backwards Dijkstra */
typedef struct {
    double d;
    int idx;
} HeapNode;

static void plan_beta_step_c(
    int N, int xr, int xc, int gr, int gc,
    const int8_t *known, const uint8_t *pred, double beta,
    int *next_r, int *next_c, double *phi_x
) {
    int V = N * N;
    double cost[MAXV];
    double dist[MAXV];
    for (int i = 0; i < V; i++) {
        dist[i] = INF_COST;
        if (known[i] >= 0) {
            cost[i] = (known[i] == 1) ? INF_COST : 1.0;
        } else {
            cost[i] = (pred[i] == 1) ? (1.0 + beta) : 1.0;
        }
    }

    HeapNode heap[MAXV * 4];
    int hsz = 0;
    int g_idx = gr * N + gc;
    dist[g_idx] = 0.0;
    heap[hsz++] = (HeapNode){0.0, g_idx};

    while (hsz > 0) {
        HeapNode top = heap[0];
        heap[0] = heap[--hsz];
        int i = 0;
        while (1) {
            int l = 2 * i + 1, r = 2 * i + 2, sm = i;
            if (l < hsz && heap[l].d < heap[sm].d) sm = l;
            if (r < hsz && heap[r].d < heap[sm].d) sm = r;
            if (sm == i) break;
            HeapNode tmp = heap[i]; heap[i] = heap[sm]; heap[sm] = tmp;
            i = sm;
        }
        if (top.d > dist[top.idx]) continue;
        double sc = cost[top.idx];
        if (sc >= INF_COST) continue;
        double nd = top.d + sc;
        int vr = top.idx / N, vc = top.idx % N;
        for (int k = 0; k < 4; k++) {
            int ur = vr + DR[k], uc = vc + DC[k];
            if (ur >= 0 && ur < N && uc >= 0 && uc < N) {
                int ui = ur * N + uc;
                if (nd < dist[ui]) {
                    dist[ui] = nd;
                    int pos = hsz++;
                    heap[pos] = (HeapNode){nd, ui};
                    while (pos > 0) {
                        int p = (pos - 1) / 2;
                        if (heap[p].d <= heap[pos].d) break;
                        HeapNode tmp = heap[p]; heap[p] = heap[pos]; heap[pos] = tmp;
                        pos = p;
                    }
                }
            }
        }
    }

    int best_r = -1, best_c = -1;
    double best_val = INF_COST;
    for (int k = 0; k < 4; k++) {
        int ur = xr + DR[k], uc = xc + DC[k];
        if (ur >= 0 && ur < N && uc >= 0 && uc < N) {
            int ui = ur * N + uc;
            double val = cost[ui] + dist[ui];
            if (val < best_val - 1e-12) {
                best_val = val;
                best_r = ur;
                best_c = uc;
            }
        }
    }
    *next_r = best_r;
    *next_c = best_c;
    *phi_x = dist[xr * N + xc];
}

static inline int is_blocked_c(int N, const uint8_t *grid, int r, int c) {
    return (r < 0 || r >= N || c < 0 || c >= N || grid[r * N + c] == 1);
}

static inline int l1_c(int r1, int c1, int r2, int c2) {
    return abs(r1 - r2) + abs(c1 - c2);
}

static int run_gridbug1_c(
    int N, const uint8_t *grid, int sr, int sc, int gr, int gc,
    int horizon, int steps_already, int *arrived
) {
    int xr = sr, xc = sc, t = steps_already;
    if (xr == gr && xc == gc) { *arrived = 1; return t; }

    int loop_r[MAXV * 4], loop_c[MAXV * 4];
    while (t < horizon && (xr != gr || xc != gc)) {
        int dr_tot = gr - xr, dc_tot = gc - xc;
        int cand_dr[2], cand_dc[2], n_cand = 0;
        int r_ok = (dr_tot != 0), c_ok = (dc_tot != 0);
        int r_dir = (dr_tot > 0 ? 1 : -1);
        int c_dir = (dc_tot > 0 ? 1 : -1);
        if (abs(dr_tot) >= abs(dc_tot)) {
            if (r_ok) { cand_dr[n_cand] = r_dir; cand_dc[n_cand] = 0; n_cand++; }
            if (c_ok) { cand_dr[n_cand] = 0; cand_dc[n_cand] = c_dir; n_cand++; }
        } else {
            if (c_ok) { cand_dr[n_cand] = 0; cand_dc[n_cand] = c_dir; n_cand++; }
            if (r_ok) { cand_dr[n_cand] = r_dir; cand_dc[n_cand] = 0; n_cand++; }
        }
        int moved = 0, hit_dr = 0, hit_dc = 0, has_hit = 0;
        for (int k = 0; k < n_cand; k++) {
            int nr = xr + cand_dr[k], nc = xc + cand_dc[k];
            if (!is_blocked_c(N, grid, nr, nc)) {
                xr = nr; xc = nc; t++;
                if (xr == gr && xc == gc) { *arrived = 1; return t; }
                if (t >= horizon) { *arrived = 0; return t; }
                moved = 1;
                break;
            } else if (!has_hit) {
                hit_dr = cand_dr[k]; hit_dc = cand_dc[k]; has_hit = 1;
            }
        }
        if (moved) continue;

        int e0_r = xr, e0_c = xc, e0_ldr = hit_dr, e0_ldc = hit_dc;
        int cur_r = e0_r, cur_c = e0_c, ldr = e0_ldr, ldc = e0_ldc;
        int P = 0;
        loop_r[0] = cur_r; loop_c[0] = cur_c;
        int best_dist = l1_c(cur_r, cur_c, gr, gc);
        int best_idx = 0;

        while (t < horizon) {
            int hdr = ldc, hdc = -ldr; /* right(l) */
            int ar = cur_r + hdr, ac = cur_c + hdc;
            int nr, nc, nldr, nldc;
            if (is_blocked_c(N, grid, ar, ac)) {
                nr = cur_r; nc = cur_c; nldr = hdr; nldc = hdc;
            } else {
                xr = ar; xc = ac; t++;
                P++;
                loop_r[P] = ar; loop_c[P] = ac;
                int da = l1_c(ar, ac, gr, gc);
                if (da < best_dist) { best_dist = da; best_idx = P; }
                if (xr == gr && xc == gc) { *arrived = 1; return t; }
                if (t >= horizon) { *arrived = 0; return t; }

                int dr_cell = ar + ldr, dc_cell = ac + ldc;
                if (is_blocked_c(N, grid, dr_cell, dc_cell)) {
                    nr = ar; nc = ac; nldr = ldr; nldc = ldc;
                } else {
                    xr = dr_cell; xc = dc_cell; t++;
                    P++;
                    loop_r[P] = dr_cell; loop_c[P] = dc_cell;
                    int dd = l1_c(dr_cell, dc_cell, gr, gc);
                    if (dd < best_dist) { best_dist = dd; best_idx = P; }
                    if (xr == gr && xc == gc) { *arrived = 1; return t; }
                    if (t >= horizon) { *arrived = 0; return t; }
                    nr = dr_cell; nc = dc_cell; nldr = -hdr; nldc = -hdc;
                }
            }
            cur_r = nr; cur_c = nc; ldr = nldr; ldc = nldc;
            if (cur_r == e0_r && cur_c == e0_c && ldr == e0_ldr && ldc == e0_ldc) break;
        }
        if (t >= horizon) { *arrived = (xr == gr && xc == gc); return t; }

        if (best_idx > 0) {
            if (best_idx <= P - best_idx) {
                for (int idx = 1; idx <= best_idx; idx++) {
                    xr = loop_r[idx]; xc = loop_c[idx]; t++;
                    if (xr == gr && xc == gc) { *arrived = 1; return t; }
                    if (t >= horizon) { *arrived = 0; return t; }
                }
            } else {
                for (int idx = P - 1; idx >= best_idx; idx--) {
                    xr = loop_r[idx]; xc = loop_c[idx]; t++;
                    if (xr == gr && xc == gc) { *arrived = 1; return t; }
                    if (t >= horizon) { *arrived = 0; return t; }
                }
            }
        }
    }
    *arrived = (xr == gr && xc == gc);
    return t;
}

/*
 * Run one simulation.
 * algo: 0=naive, 1=greedy, 2=wg, 3=wg_lb, 4=ag
 * pred_mode: 0=iid_random(eps), 1=adversarial_barrier_pingpong,
 *            2=distance_graded(eps, d_sat=10)
 * Returns steps; sets *out_arrived (0/1) and *out_switched (0/1).
 */
int simulate_run_c(
    int N, const uint8_t *grid, int sr, int sc, int gr, int gc,
    int n, int M, int los, int algo, int pred_mode, double eps,
    uint64_t *rng, double beta, double lam,
    double beta_max, double eps_ref, double lam0, double lam_max,
    int horizon, int *out_arrived, int *out_switched
) {
    int V = N * N;
    int xr = sr, xc = sc;
    /* LRU buffer stored oldest->newest */
    int buf[MAXV];
    int buf_len = 0;
    uint8_t in_buf[MAXV];
    memset(in_buf, 0, (size_t)V);

    double theta_prev = 1.0;
    double L_hat = -1.0, h0 = -1.0;
    *out_switched = 0;

    /* For deterministic Naive loop detection */
    #define HASH_SZ 16384
    uint64_t seen_hashes[HASH_SZ];
    uint8_t seen_used[HASH_SZ];
    if (algo == 0) memset(seen_used, 0, sizeof(seen_used));

    int vis[MAXV];
    int8_t known[MAXV];
    uint8_t pred[MAXV];
    uint8_t is_vis[MAXV];

    for (int t = 0; t < horizon; t++) {
        if (xr == gr && xc == gc) {
            *out_arrived = 1;
            return t;
        }

        int n_vis = compute_window(N, grid, xr, xc, n, los, vis);
        memset(is_vis, 0, (size_t)V);
        for (int i = 0; i < n_vis; i++) is_vis[vis[i]] = 1;

        /* Naive loop check on (x, ordered buf) */
        if (algo == 0) {
            uint64_t h = 14695981039346656037ULL;
            h = (h ^ (uint64_t)(xr * N + xc)) * 1099511628211ULL;
            h = (h ^ (uint64_t)buf_len) * 1099511628211ULL;
            for (int i = 0; i < buf_len; i++) {
                h = (h ^ (uint64_t)buf[i]) * 1099511628211ULL;
            }
            uint32_t slot = (uint32_t)(h & (HASH_SZ - 1));
            int found = 0;
            while (seen_used[slot]) {
                if (seen_hashes[slot] == h) { found = 1; break; }
                slot = (slot + 1) & (HASH_SZ - 1);
            }
            if (found) {
                *out_arrived = 0;
                return horizon;
            }
            seen_used[slot] = 1;
            seen_hashes[slot] = h;
        }

        /* Build known[] and S_t */
        for (int i = 0; i < V; i++) known[i] = -1;
        int S_cells[MAXV];
        int n_S = 0;
        for (int i = 0; i < buf_len; i++) {
            int idx = buf[i];
            known[idx] = (int8_t)grid[idx];
            if (!is_vis[idx]) S_cells[n_S++] = idx;
        }
        for (int i = 0; i < n_vis; i++) {
            int idx = vis[i];
            known[idx] = (int8_t)grid[idx];
        }

        /* Generate prediction pred[] */
        if (algo == 0) {
            memset(pred, 0, (size_t)V);
        } else if (pred_mode == 1) {
            /*
             * Adversarial barrier ping-pong predictor:
             * Even t: predict walls at all cells at L1 distance n+1..n+2 from x except North/West exits,
             *         plus predict walls on cells closer to g to steer away.
             * Odd  t: predict walls at all cells at L1 distance n+1..n+2 from x except South/East exits.
             * Specifically: create a decoy ring/wall just outside window with alternating opposite gaps!
             */
            for (int i = 0; i < V; i++) pred[i] = 0;
            int r_ring = n + 2;
            for (int rr = 0; rr < N; rr++) {
                for (int cc = 0; cc < N; cc++) {
                    int d = abs(rr - xr) + abs(cc - xc);
                    if (d == r_ring) {
                        /* Leave a single open gap that alternates side each step */
                        if (t % 2 == 0) {
                            /* Even: open gap on West/North side (away from g) */
                            int is_gap = (xc >= r_ring && rr == xr && cc == xc - r_ring) ||
                                         (xc < r_ring && xr >= r_ring && cc == xc && rr == xr - r_ring);
                            if (!is_gap) pred[rr * N + cc] = 1;
                        } else {
                            /* Odd: open gap on East/South side (toward g) */
                            int is_gap = (xc + r_ring < N && rr == xr && cc == xc + r_ring) ||
                                         (xc + r_ring >= N && xr + r_ring < N && cc == xc && rr == xr + r_ring);
                            if (!is_gap) pred[rr * N + cc] = 1;
                        }
                    }
                }
            }
            /* At t=0 also predict true-path interior cells as walls to test worst-case L_hat */
            if (t == 0) {
                for (int i = 0; i < V; i++) {
                    if (known[i] < 0) pred[i] = 1;
                }
            }
        } else if (eps == 0.0) {
            memcpy(pred, grid, (size_t)V);
        } else if (pred_mode == 2) {
            /* Distance-graded error: f(d) = eps * min(1, d / d_sat) with d_sat = 10,
             * where d = max(0, |r - xr| + |c - xc| - n) is L1 distance outside W(x). */
            const double d_sat = 10.0;
            for (int rr = 0; rr < N; rr++) {
                for (int cc = 0; cc < N; cc++) {
                    int idx = rr * N + cc;
                    int d = abs(rr - xr) + abs(cc - xc) - n;
                    if (d <= 0 || (rr == gr && cc == gc)) {
                        pred[idx] = grid[idx];
                    } else {
                        double p = eps * ((double)d < d_sat ? ((double)d / d_sat) : 1.0);
                        pred[idx] = (rand_uniform(rng) < p) ? (uint8_t)(1 - grid[idx]) : grid[idx];
                    }
                }
            }
        } else {
            for (int i = 0; i < V; i++) {
                pred[i] = (rand_uniform(rng) < eps) ? (uint8_t)(1 - grid[i]) : grid[i];
            }
        }

        double beta_t = 0.0, tau_t = 1e18;
        if (algo == 0) {
            beta_t = 0.0;
        } else if (algo == 1) {
            beta_t = (double)V;
        } else if (algo == 2) {
            beta_t = beta;
            if (L_hat < 0.0) {
                int dummy_r, dummy_c;
                plan_beta_step_c(N, xr, xc, gr, gc, known, pred, beta, &dummy_r, &dummy_c, &L_hat);
            }
            tau_t = (lam >= 1.0) ? 1e18 : (L_hat / (1.0 - lam));
        } else if (algo == 3) {
            beta_t = beta;
            if (h0 < 0.0) {
                int dummy_r, dummy_c;
                plan_beta_step_c(N, xr, xc, gr, gc, known, pred, 0.0, &dummy_r, &dummy_c, &h0);
            }
            tau_t = (lam >= 1.0) ? 1e18 : (h0 / (1.0 - lam));
        } else if (algo == 4) {
            double theta_t;
            if (n_S > 0) {
                int err_cnt = 0;
                for (int i = 0; i < n_S; i++) {
                    int idx = S_cells[i];
                    if (pred[idx] != grid[idx]) err_cnt++;
                }
                double eps_hat = (double)err_cnt / (double)n_S;
                theta_t = 1.0 - eps_hat / eps_ref;
                if (theta_t < 0.0) theta_t = 0.0;
            } else {
                theta_t = theta_prev;
            }
            theta_prev = theta_t;
            beta_t = beta_max * theta_t;
            double lam_t = lam0 * (0.5 + theta_t);
            if (lam_t > lam_max) lam_t = lam_max;
            if (L_hat < 0.0) {
                int dummy_r, dummy_c;
                plan_beta_step_c(N, xr, xc, gr, gc, known, pred, beta_max, &dummy_r, &dummy_c, &L_hat);
            }
            tau_t = L_hat / (1.0 - lam_t);
        }

        if ((double)t >= tau_t) {
            *out_switched = 1;
            return run_gridbug1_c(N, grid, xr, xc, gr, gc, horizon, t, out_arrived);
        }

        int nxt_r, nxt_c;
        double dummy_phi;
        plan_beta_step_c(N, xr, xc, gr, gc, known, pred, beta_t, &nxt_r, &nxt_c, &dummy_phi);

        /* Update LRU buffer */
        if (M > 0) {
            for (int i = 0; i < n_vis; i++) {
                int cell = vis[i];
                if (in_buf[cell]) {
                    /* Move cell to end of buf */
                    int pos = 0;
                    while (buf[pos] != cell) pos++;
                    for (int k = pos; k < buf_len - 1; k++) buf[k] = buf[k + 1];
                    buf[buf_len - 1] = cell;
                } else {
                    if (buf_len == M) {
                        in_buf[buf[0]] = 0;
                        for (int k = 0; k < buf_len - 1; k++) buf[k] = buf[k + 1];
                        buf_len--;
                    }
                    buf[buf_len++] = cell;
                    in_buf[cell] = 1;
                }
            }
        }

        xr = nxt_r;
        xc = nxt_c;
    }

    *out_arrived = (xr == gr && xc == gc);
    return horizon;
}
