# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""GT-free per-scene sigma calibration (k + shrink, cross-view pairs, fit and sigma
map)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from scipy.optimize import minimize

from .bank import DeviceBank, _refuse, pieces, view_step, working_dtype

GUARD_ULP, PER_SCENE, NEIGHBOURS, GATE = 64, 100_000, 4, 0.05
#: fewest observed query cells (n >= 1) that anchor the observed-only map (b_med);
#: fewer refuse
MIN_QUERY = 100


def device_scalar(
    value: float | np.floating, dtype: torch.dtype, device: torch.device
) -> torch.Tensor:
    """0-dim tensor scalar on `device` so division stays IEEE rather than
    reciprocal-mul."""
    return torch.tensor(value, dtype=dtype, device=device)


@torch.no_grad()
def exact_sum(x: torch.Tensor, quantum_log2: int) -> float | None:
    """Exact float64 sum of 1-D tensor `x` via integer scaling, or None for host
    fallback."""
    if x.numel() == 0:
        return 0.0
    # Limit scratch to a block. Both overflow tests still cover the
    # entire input, so the choice of host fallback is unchanged.
    total = magnitude = 0
    for block in x.split(1 << 20):
        xs = block.double() * 2.0**quantum_log2
        if (
            not bool((xs == xs.round()).all())
            or float(xs.abs().max()) * x.numel() >= 2.0**62
        ):
            return None
        xi = xs.long()
        del xs
        magnitude += int(xi.abs().sum())
        if magnitude >= 2**53:
            return None
        total += int(xi.sum())
        del xi
    return float(total) * 2.0**-quantum_log2


def rstd(z: np.ndarray) -> float:
    """Robust standard deviation 1.4826 * MAD over finite elements."""
    z = z[np.isfinite(z)]
    return (
        float("nan")
        if z.size == 0
        else float(1.4826 * np.median(np.abs(z - np.median(z))))
    )


def pair_z(pairs: dict[str, np.ndarray], sq: np.ndarray, sj: np.ndarray) -> np.ndarray:
    """Pair-normalized signed log-depth difference Delta / sqrt((a * s_i)^2 + s_j^2)."""
    return pairs["delta"] / np.sqrt((pairs["a"] * sq[pairs["qi"]]) ** 2 + sj**2)


def bilinear(
    img: torch.Tensor,
    gx: torch.Tensor,
    gy: torch.Tensor,
    guard: float = 0.02,
    storage=None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Bilinear sample on (H, W) `img`, rejecting non-finite, non-positive or
    >`guard` edges."""
    H, W = img.shape
    x0, y0 = torch.floor(gx).long(), torch.floor(gy).long()
    ok = (x0 >= 0) & (y0 >= 0) & (x0 + 1 < W) & (y0 + 1 < H)
    x0c, y0c = x0.clamp(0, W - 2), y0.clamp(0, H - 2)
    ax, ay = gx - x0c, gy - y0c
    T = torch.stack([img[y0c + dy, x0c + dx] for dy in (0, 1) for dx in (0, 1)])
    # Widen the four taps only. The source depths are always float32.
    T = T.to(storage).to(gx.dtype)
    ok &= torch.isfinite(T).all(0) & (T > 0).all(0)
    Tm = torch.where(torch.isfinite(T), T, torch.ones_like(T))
    ok &= Tm.max(0).values < (1 + guard) * Tm.min(0).values
    v = (1 - ay) * ((1 - ax) * Tm[0] + ax * Tm[1]) + ay * (
        (1 - ax) * Tm[2] + ax * Tm[3]
    )
    return v, ok


def fit_power_law(
    logb_q: np.ndarray, logb_j: np.ndarray, zfun, nb: int = 10
) -> np.ndarray:
    """Nelder-Mead power-law fit (alpha, beta) with decile membership indices built
    once."""
    mid = 0.5 * (logb_q + logb_j)
    edges = np.quantile(mid, np.linspace(0, 1, nb + 1))
    b = np.clip(np.searchsorted(edges, mid) - 1, 0, nb - 1)
    idx = [np.flatnonzero(b == kk) for kk in range(nb)]
    obj = lambda th: sum(
        np.log(max(rstd(z[ix]), 1e-9)) ** 2 for z in (zfun(th),) for ix in idx
    )
    th0 = np.array([np.log(max(rstd(zfun(np.array([0.0, 1.0]))), 1e-9)), 1.0])
    return minimize(
        obj,
        th0,
        method="Nelder-Mead",
        options={"xatol": 1e-4, "fatol": 1e-6, "maxiter": 400},
    ).x


@torch.no_grad()
def order_stats(v: torch.Tensor, ks: list[int]) -> list[float]:
    """Exact 0-based order statistics `ks` of a 1-D NaN-free tensor via strided
    bracketing."""
    m = v.numel()
    s = v[:: max(1, m // 65536)].sort().values
    ns = s.numel()
    for margin in (0.01, 0.05, 0.25):
        lo = s[max(0, int(ns * (min(ks) / m - margin)))]
        hi = s[min(ns - 1, int(ns * (max(ks) / m + margin)) + 1)]
        c_lo, c_hi = int((v < lo).sum()), int((v <= hi).sum())
        if c_lo <= min(ks) and max(ks) < c_hi:
            band = v[(v >= lo) & (v <= hi)].sort().values
            return [float(band[k - c_lo]) for k in ks]
    return [float(torch.kthvalue(v, k + 1).values) for k in ks]


@torch.no_grad()
def median_like_numpy(v: torch.Tensor) -> float:
    """Exact numpy-convention median of a non-empty 1-D float64 tensor."""
    m = v.numel()
    if m == 0:
        raise _refuse(
            "median_like_numpy", "0 elements", "empty tensor", "pass finite values"
        )
    h = m // 2
    if m % 2:
        return order_stats(v, [h])[0]
    a, b = order_stats(v, [h - 1, h])
    return (a + b) / 2


@dataclass(frozen=True)
class CalPairs:
    """Host-compact query and cross-view pair arrays produced for the CPU
    calibration fit."""

    queries: dict[str, np.ndarray]
    pairs: dict[str, np.ndarray]
    k: float
    n_query: int
    n_pairs: int
    gated_pct: float
    #: the anchor's query cells: observed cells only (n >= 1), else every cell with
    #: depth and sigma (the all-cell anchor)
    observed_only: bool = False


@dataclass(frozen=True)
class CalParams:
    """Fitted GT-free per-scene calibration parameters."""

    k: float
    alpha: float
    beta: float
    b_med: float
    sqrt_k: float
    T: float


@dataclass(frozen=True)
class CalResult:
    """Output of the sigma calibration stage: fitted parameters, sigma map (%) and
    diagnostics."""

    params: CalParams
    sigma_pct: torch.Tensor
    k_map: float
    n_query: int
    n_pairs: int
    gated_pct: float
    guard_recomputed_px: int | None
    median_sigma_pct: float
    finite_pct: float
    #: "all" (queries over every cell with depth and sigma) or
    #: "observed" (queries over observed cells only, n >= 1: `run_dense_prep`'s
    #: fallback where the blend would refuse on the all-cell anchor's map)
    anchor: str = "all"
    #: b_med of the all-cell anchor where it was computed (`run_dense_prep` computes it
    #: first on every run), else None
    b_med_all: float | None = None
    #: b_med of the observed-only anchor where it was computed, else None
    b_med_observed: float | None = None


def _raw_sigma32(bank: DeviceBank) -> torch.Tensor:
    """The float32 raw sigma `k_and_shrink` returns, on which queries are drawn."""
    return bank.sigma_raw.float()


def _terms(bank, sl, dtype):
    sig, B, n = (x[sl].to(dtype) for x in (bank.sigma_raw, bank.B, bank.n))
    return sig, B, n, torch.clamp_min(2 * n - 1, 0)


def _scene_k(bank, parts, dtype, *, pairs):
    """Keep the global mask order, including for NumPy's pairwise summation.
    The integer shortcut, when applicable, makes every partial sum exact in
    float64, so the same NumPy fallback also covers that case in pieces."""
    n_ok = 0
    if len(parts) > 1:
        buf = np.empty(
            (2, bank.depths.numel()),
            np.float64 if dtype == torch.float64 else np.float32,
        )
    for sl in parts:
        sig, B, n, dof = _terms(bank, sl, dtype)
        ok = torch.isfinite(sig) & (n >= 1) & torch.isfinite(B)
        if pairs:
            D = bank.depths[sl]
            ok &= torch.isfinite(D) & (D > 0)
        end = n_ok + int(ok.sum())
        sums = []
        for i, (x, q) in enumerate(((B, 24), (dof, 0))):
            v = x[ok]
            if len(parts) == 1:
                a = exact_sum(v, q)
                sums.append(v.cpu().numpy().sum(dtype=np.float64) if a is None else a)
            else:
                torch.from_numpy(buf[i, n_ok:end]).copy_(v)
            del v
        n_ok = end
        del sig, B, n, dof, ok, x
    if len(parts) > 1:
        sums = [v[:n_ok].sum(dtype=np.float64) for v in buf]
    where = "calibrate.k_and_shrink" if pairs else "calibrate.compute_sigma_map"
    if n_ok == 0:
        raise _refuse(
            where,
            "eligible=0",
            "no valid pixels for k",
            "provide finite depth/sigma/B with n>=1",
        )
    sB, sD = sums
    k = float(sB / sD) if sD > 0 else float("nan")
    if not (np.isfinite(k) and k > 0):
        raise _refuse(
            where,
            f"k={k} (eligible={n_ok})",
            "k must be finite and positive",
            "check B and n",
        )
    return k


def _shrink(B, dof, k):
    return torch.sqrt(
        (2 * k + torch.nan_to_num(B)) / (2 + dof) / device_scalar(k, B.dtype, B.device)
    )


@torch.no_grad()
def k_and_shrink(
    bank: DeviceBank, *, views_per_piece=None
) -> tuple[float, torch.Tensor, torch.Tensor]:
    """Scene scale and float32 maps. Sampling still sees all views together."""
    # On a dense mask, four float planes, the mask, three int64
    # indices and the gathered values can coexist (45 bytes per cell).
    step = view_step(
        bank.device, bank.depths.shape, 38, fixed=8, views_per_piece=views_per_piece
    )
    parts = pieces(len(bank.depths), step)
    k = _scene_k(bank, parts, torch.float32, pairs=True)
    sig = _raw_sigma32(bank)
    if len(parts) > 1:
        shrink = torch.empty_like(sig)
    for sl in parts:
        _, B, n, dof = _terms(bank, sl, torch.float32)
        if len(parts) == 1:
            shrink = _shrink(B, dof, k)
        else:
            shrink[sl] = _shrink(B, dof, k)
        del B, n, dof, _
    return k, sig, shrink


def query_cells(
    bank: DeviceBank, sig: torch.Tensor, *, observed_only: bool = False
) -> torch.Tensor:
    """The cells `sample_pairs` draws queries from and reads partners on: a positive
    finite depth and sigma (`sig`, `k_and_shrink`'s raw sigma), with `observed_only`
    also n >= 1 (a NaN count is not observed)."""
    Dt = bank.depths
    okt = torch.isfinite(Dt) & (Dt > 0) & torch.isfinite(sig) & (sig > 0)
    if observed_only:
        okt &= bank.n >= 1
    return okt


@torch.no_grad()
def unobserved_query_cells(bank: DeviceBank) -> int:
    """Query cells excluded by the observed-only anchor (n < 1
    or NaN): with none, both anchors draw the same cells and give the same map."""
    okt = query_cells(bank, _raw_sigma32(bank))
    return int((okt & ~(bank.n >= 1)).sum())


@torch.no_grad()
def sample_pairs(
    bank: DeviceBank,
    sig: torch.Tensor,
    shrink: torch.Tensor,
    k: float,
    rng: np.random.Generator,
    *,
    per_scene: int = PER_SCENE,
    neighbours: int = NEIGHBOURS,
    gate: float = GATE,
    precision: str = "float32",
    depth_storage: str = "float32",
    observed_only: bool = False,
    min_query: int = MIN_QUERY,
) -> CalPairs:
    """Draw query pixels using `rng` in view order and form cross-view depth-
    difference pairs.

    With `observed_only` (the fallback anchor of `run_dense_prep`) queries and
    their partners are observed cells only (n >= 1, the cells `k` counts): an
    unobserved cell's sigma is the prior's alone, so its share of the scene does not
    move the fit or the anchor b_med (the median query). Fewer than `min_query`
    observed queries refuse with the count.

    The cameras: K, or the bank's `camera` model beyond it (`lens.ViewCameras`): the
    query lifts through its unprojection (a pixel outside the domain has no pairs) and
    projects into each neighbour through its projection, valid in front and within
    the neighbour's reach."""
    Dt, dev = bank.depths, bank.device
    dtype = working_dtype(precision)
    storage_dtype = working_dtype(depth_storage)
    n_views, H, W = Dt.shape
    R64, t64 = bank.R.astype(precision), bank.t.astype(precision)
    K64, size64 = bank.K.astype(precision), bank.image_size.astype(precision)
    okt = query_cells(bank, sig, observed_only=observed_only)
    ok = okt.cpu().numpy()
    cam = bank.camera
    reach = None if cam is None else cam.reach(bank.image_size)
    C, Z = -np.einsum("nji,nj->ni", R64, t64), R64[:, 2, :]
    Q = int(np.ceil(per_scene / n_views))
    draws = [
        rng.choice(np.flatnonzero(ok[i]), min(Q, int(ok[i].sum())), replace=False)
        for i in range(n_views)
    ]
    lens = np.asarray([len(d) for d in draws], dtype=np.int64)
    if observed_only and int(lens.sum()) < max(min_query, 1):
        raise _refuse(
            "calibrate.sample_pairs",
            f"n_query={int(lens.sum())} (observed cells={int(ok.sum())})",
            f"fewer than {max(min_query, 1)} observed query pixels for the anchor",
            "provide positive finite depth and sigma on cells with n >= 1",
        )
    if int(lens.sum()) == 0:
        raise _refuse(
            "calibrate.sample_pairs",
            "n_query=0",
            "no eligible query pixels",
            "provide positive finite depth and sigma",
        )
    offs = np.concatenate([[0], np.cumsum(lens)])
    allidx = np.concatenate(draws)
    yx = torch.as_tensor(np.stack([allidx // W, allidx % W]), device=dev)
    Rg, tg = (
        torch.as_tensor(R64, device=dev),
        torch.as_tensor(t64, device=dev),
    )
    q_sig, q_sh, masks, vals, qi = [], [], [], [], []
    for i in range(n_views):
        y, x, base = (
            yx[0, offs[i] : offs[i + 1]],
            yx[1, offs[i] : offs[i + 1]],
            int(offs[i]),
        )
        d = Dt[i, y, x].to(dtype)
        u, v, Ki = (
            (x.to(dtype) + 0.5) * size64[i, 0] / W,
            (y.to(dtype) + 0.5) * size64[i, 1] / H,
            K64[i],
        )
        if cam is None:
            Xc = torch.stack(
                [(u - Ki[0, 2]) / Ki[0, 0] * d, (v - Ki[1, 2]) / Ki[1, 1] * d, d], -1
            )
        else:
            rx, ry, oki = cam.lift(i, u, v)
            Xc = torch.stack([rx * d, ry * d, d], -1)
        Ri, ti = Rg[i].clone(), tg[i].clone()
        Xw = (Xc - ti) @ Ri
        q_sig.append(sig[i, y, x])
        q_sh.append(shrink[i, y, x])
        cand = [
            j
            for j in np.argsort(np.linalg.norm(C - C[i], axis=1))
            if j != i and Z[i] @ Z[j] > 0.5
        ][:neighbours]
        for j in cand:
            Rj, tj, Kj = Rg[j].clone(), tg[j].clone(), K64[j]
            Y = Xw @ Rj.T + tj
            z = Y[:, 2]
            if cam is None:
                gx = (Kj[0, 0] * Y[:, 0] / z + Kj[0, 2]) * W / size64[j, 0] - 0.5
                gy = (Kj[1, 1] * Y[:, 1] / z + Kj[1, 2]) * H / size64[j, 1] - 0.5
            else:
                pu, pv, okp = cam.project(j, Y[:, 0], Y[:, 1], z, reach)
                gx, gy = pu * W / size64[j, 0] - 0.5, pv * H / size64[j, 1] - 0.5
            dj, okj = bilinear(Dt[j], gx, gy, 0.02, storage_dtype)
            okj &= z > 0
            if cam is not None:
                okj &= okp & oki
            nx, ny = (
                gx.round().long().clamp(0, W - 1),
                gy.round().long().clamp(0, H - 1),
            )
            sj = sig[j, ny, nx].to(dtype)
            okj &= okt[j, ny, nx]
            t_ji = t64[j] - R64[j] @ R64[i].T @ t64[i]
            a, delta = 1.0 - t_ji[2] / z, torch.log(z) - torch.log(dj)
            masks.append(okj)
            vals.append(torch.stack([a, delta, sj, shrink[j, ny, nx].to(dtype)]))
            qi.append(base + np.arange(int(lens[i])))
    if not masks:
        raise _refuse(
            "calibrate.sample_pairs",
            f"views={n_views}, pairs=0",
            "no compatible neighbour views",
            "provide >=2 overlapping forward-facing views",
        )
    q = {
        "sig": torch.cat(q_sig).cpu().numpy().astype(np.float64),
        "sh": torch.cat(q_sh).cpu().numpy().astype(np.float64),
    }
    m = torch.cat(masks)
    V = torch.cat(vals, 1)[:, m].cpu().numpy()
    p = {
        "qi": np.concatenate(qi)[m.cpu().numpy()].astype(np.int64),
        **{
            key: V[r].astype(np.float64)
            for r, key in enumerate(("a", "delta", "sig_j", "sh_j"))
        },
    }
    p["in_gate"] = np.abs(p["delta"]) < gate
    n_pairs = len(p["delta"])
    if n_pairs == 0 or not bool(p["in_gate"].any()):
        raise _refuse(
            "calibrate.sample_pairs",
            f"n_pairs={n_pairs}",
            "no in-gate cross-view pairs",
            "check scene overlap and depths",
        )
    return CalPairs(
        q,
        p,
        float(k),
        len(q["sig"]),
        n_pairs,
        float(100 * (1 - p["in_gate"].mean())),
        observed_only,
    )


def fit_calibration(cal_pairs: CalPairs, *, precision: str = "float32") -> CalParams:
    """Pure CPU Nelder-Mead fit of (T, alpha, beta, b_med, sqrt_k); safe to run on a
    CPU thread."""
    q, p, k = cal_pairs.queries, cal_pairs.pairs, cal_pairs.k
    working_dtype(precision)
    if precision != "float64":

        def narrow(values):
            return {
                key: v.astype(precision) if v.dtype.kind == "f" else v
                for key, v in values.items()
            }

        q, p = narrow(q), narrow(p)
    bq, bj, g = q["sig"] * q["sh"], p["sig_j"] * p["sh_j"], p["in_gate"]
    pg = {kk: v[g] for kk, v in p.items()}
    T = rstd(pair_z(pg, bq, bj[g]))

    def zf(th, pg=pg, bq=bq, bjg=bj[g]):
        th = np.asarray(th, dtype=precision)
        return pair_z(pg, np.exp(th[0]) * bq ** th[1], np.exp(th[0]) * bjg ** th[1])

    al, be = fit_power_law(np.log(bq[pg["qi"]]), np.log(bj[g]), zf)
    return CalParams(
        float(k),
        float(al),
        float(be),
        float(np.median(bq)),
        float(np.sqrt(k)),
        float(T),
    )


def _map_dtype(precision: str) -> torch.dtype:
    """Map modes share float32 intermediates; power64 widens only the final power."""
    if precision == "float32_power64":
        return torch.float32
    return working_dtype(precision)


@torch.no_grad()
def compute_sigma_map(
    bank: DeviceBank,
    params: CalParams,
    *,
    precision: str = "float32",
    views_per_piece=None,
) -> tuple[torch.Tensor, dict[str, float | int | None]]:
    """Form the percent sigma map; float32_power64 widens the final power on device.

    Float32 has no rounding guard (count None); power64 and float64 use the
    float64 margin and host recomputation at ambiguous float32 boundaries.
    """
    dtype, dev = _map_dtype(precision), bank.device
    # A double map over a narrow bank also holds a widened raw sigma.
    work = 54 + (8 if dtype == torch.float64 and bank.sigma_raw.dtype != dtype else 0)
    step = view_step(
        dev, bank.depths.shape, work, fixed=4, views_per_piece=views_per_piece
    )
    parts = pieces(len(bank.depths), step)
    k = _scene_k(bank, parts, dtype, pairs=False)
    if not (abs(params.sqrt_k - np.sqrt(k)) < 1e-3 * np.sqrt(k)):
        raise _refuse(
            "calibrate.compute_sigma_map",
            f"sqrt_k={params.sqrt_k} vs {np.sqrt(k)}",
            "mismatched calibration k",
            "refit params for this bank",
        )
    n_guard = count = 0
    if len(parts) > 1:
        values = np.empty(bank.depths.numel(), np.float64)
        pct = torch.empty_like(bank.depths, memory_format=torch.contiguous_format)
    for sl in parts:
        block, finite, guards = _sigma_piece(bank, sl, params, k, precision, dtype)
        n_guard += guards
        if len(parts) == 1:
            pct, values = block, finite
        else:
            pct[sl] = block
            torch.from_numpy(values[count : count + len(finite)]).copy_(finite)
        count += len(finite)
        del block, finite
    if not count:
        raise _refuse(
            "calibrate.compute_sigma_map",
            "finite=0",
            "no finite calibrated sigma pixels",
            "check sigma_raw, B, n and calibration params",
        )
    med = (
        median_like_numpy(values)
        if len(parts) == 1
        else np.median(values[:count], overwrite_input=True)
    )
    return pct, {
        "k_map": k,
        "guard_recomputed_px": None if precision == "float32" else n_guard,
        "median_sigma_pct": float(np.float64(med) * 100),
        "finite_pct": float(count / pct.numel() * 100),
    }


def _sigma_piece(bank, sl, params, k, precision, dtype):
    dev = bank.device
    sig, B, n, dof = _terms(bank, sl, dtype)
    st = sig * _shrink(B, dof, k)
    del B, n, dof
    if precision == "float32_power64":
        st, dtype = st.double(), torch.float64
    c1, fin_st = np.sqrt(k) * params.b_med, torch.isfinite(st)
    sig_cal = torch.where(
        fin_st,
        c1 * torch.pow(st / device_scalar(params.b_med, dtype, dev), params.beta),
        torch.full_like(st, float("inf")),
    )
    y = sig_cal * 100
    pct = y.float().contiguous()
    eps = GUARD_ULP * 2.0**-52
    risky = (
        fin_st
        & torch.isfinite(y)
        & ((y * (1 - eps)).float() != (y * (1 + eps)).float())
    )
    ri = torch.nonzero(risky.flatten()).squeeze(1)
    n_guard = len(ri)
    if n_guard:
        stc = st.flatten()[ri].cpu().numpy().astype(np.float64)
        fix = (
            (np.sqrt(k) * params.b_med * (stc / params.b_med) ** params.beta) * 100
        ).astype(np.float32)
        pct.view(-1)[ri] = torch.from_numpy(fix).to(dev)
    del st, y, risky, fin_st, ri
    return pct, sig_cal[torch.isfinite(sig_cal)], n_guard


@dataclass(frozen=True)
class SigmaCalibrator:
    """Sigma calibration uses all valid cells by default and only observed
    cells with `observed_only`. It
    evaluates no blend: `run_dense_prep` asks for the observed-only anchor where its
    blender would refuse on the all-cell anchor's map."""

    per_scene: int = PER_SCENE
    neighbours: int = NEIGHBOURS
    gate: float = GATE
    pair_precision: str = "float32"
    depth_storage: str = "float32"
    fit_precision: str = "float32"
    map_precision: str = "float32"
    min_query: int = MIN_QUERY
    views_per_piece: int | None = None

    def __post_init__(self):
        for value in (
            self.pair_precision,
            self.depth_storage,
            self.fit_precision,
        ):
            working_dtype(value)
        _map_dtype(self.map_precision)

    def prepare_pairs(
        self, bank: DeviceBank, rng: np.random.Generator, *, observed_only: bool = False
    ) -> CalPairs:
        k, sig32, shrink = k_and_shrink(bank, views_per_piece=self.views_per_piece)
        return sample_pairs(
            bank,
            sig32,
            shrink,
            k,
            rng,
            per_scene=self.per_scene,
            neighbours=self.neighbours,
            gate=self.gate,
            precision=self.pair_precision,
            depth_storage=self.depth_storage,
            observed_only=observed_only,
            min_query=self.min_query,
        )

    def fit(self, cal_pairs: CalPairs) -> CalParams:
        return fit_calibration(cal_pairs, precision=self.fit_precision)

    def apply(
        self, bank: DeviceBank, params: CalParams, cal_pairs: CalPairs
    ) -> CalResult:
        pct, info = compute_sigma_map(
            bank,
            params,
            precision=self.map_precision,
            views_per_piece=self.views_per_piece,
        )
        obs = cal_pairs.observed_only
        return CalResult(
            params,
            pct,
            float(info["k_map"]),
            cal_pairs.n_query,
            cal_pairs.n_pairs,
            cal_pairs.gated_pct,
            info["guard_recomputed_px"],
            float(info["median_sigma_pct"]),
            float(info["finite_pct"]),
            anchor="observed" if obs else "all",
            b_med_all=None if obs else params.b_med,
            b_med_observed=params.b_med if obs else None,
        )

    def __call__(
        self, bank: DeviceBank, rng: np.random.Generator, *, observed_only: bool = False
    ) -> CalResult:
        cal_pairs = self.prepare_pairs(bank, rng, observed_only=observed_only)
        return self.apply(bank, self.fit(cal_pairs), cal_pairs)
