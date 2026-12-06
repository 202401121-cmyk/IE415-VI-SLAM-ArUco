"""Planar landmark SLAM.

State: platform pose (x, y, yaw) and, per marker, (x, y, facing).
Modes: baseline (odometry only), ekf (online EKF-SLAM), graph (batch least squares over
all poses and markers - this is where loop closure corrects the past), relocal (known map).
"""
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def rot(a):
    return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])


def move(x, ds, dyaw):
    mid = x[2] + dyaw / 2
    return np.array([x[0] + ds * np.cos(mid), x[1] + ds * np.sin(mid), wrap(x[2] + dyaw)])


def odo_sigma(ds, dyaw, cfg):
    n = cfg["noise"]
    s = n["step_floor_m"] + n["step_rel"] * abs(ds)
    return np.array([s, s * 0.7, n["yaw_floor_rad"] + n["yaw_rel"] * abs(dyaw)])


def obs_sigma(o, cfg):
    n = cfg["noise"]
    d = np.hypot(*o["z"][:2])
    return np.array([n["range_floor_m"] + n["range_per_m2"] * d * d,
                     n["lateral_floor_m"] + n["lateral_per_m"] * d,
                     n["facing_ambiguous_rad"] if o["ambiguous"] else n["facing_rad"]])


def predict_obs(x, m):
    return np.array([*(rot(x[2]).T @ (m[:2] - x[:2])), wrap(m[2] - x[2])])


def pose_from_obs(m, z):
    yaw = wrap(m[2] - z[2])
    return np.array([*(m[:2] - rot(yaw) @ z[:2]), yaw])


def dead_reckon(odo, start=(0, 0, 0)):
    X = [np.array(start, float)]
    for ds, dy in zip(odo["ds"], odo["dyaw"]):
        X.append(move(X[-1], ds, dy))
    return np.array(X)


def ekf(odo, cfg, known=None):
    """EKF-SLAM, or EKF localisation if `known` {id: (x,y,facing)} is given."""
    K = len(odo["t"])
    start, first = np.zeros(3), 0
    if known is not None:
        hits = [(k, o) for k in range(K) for o in odo["obs"][k] if o["id"] in known and not o["ambiguous"]]
        hits = hits or [(k, o) for k in range(K) for o in odo["obs"][k] if o["id"] in known]
        if not hits:
            raise ValueError("relocalisation failed: no marker from the map was seen")
        first, o = hits[0]
        start = pose_from_obs(known[o["id"]], o["z"])
    mu, P = start.copy(), np.diag([0.05, 0.05, 0.05]) ** 2 if known is not None else np.eye(3) * 1e-8
    index, X, used, rejected = {}, np.zeros((K, 3)), 0, 0
    for k in range(first, K):
        if k > first:
            ds, dy = odo["ds"][k - 1], odo["dyaw"][k - 1]
            mid = mu[2] + dy / 2
            F = np.eye(len(mu))
            F[0, 2], F[1, 2] = -ds * np.sin(mid), ds * np.cos(mid)
            R = np.eye(len(mu))[:, :3] * 0
            R[:2, :2] = rot(mid)
            R[2, 2] = 1
            mu[:3] = move(mu[:3], ds, dy)
            P = F @ P @ F.T + R @ np.diag(odo_sigma(ds, dy, cfg) ** 2) @ R.T
        for o in odo["obs"][k]:
            i, z = o["id"], o["z"]
            Q = np.diag(obs_sigma(o, cfg) ** 2)
            if known is not None and i not in known:
                continue
            if known is None and i not in index:
                c, s, yaw = np.cos(mu[2]), np.sin(mu[2]), mu[2]
                m = np.array([*(mu[:2] + rot(yaw) @ z[:2]), wrap(yaw + z[2])])
                Gx = np.array([[1, 0, -s * z[0] - c * z[1]], [0, 1, c * z[0] - s * z[1]], [0, 0, 1]])
                Gz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
                n = len(mu)
                index[i] = n
                cross = Gx @ P[:3, :]
                new = np.zeros((n + 3, n + 3))
                new[:n, :n] = P
                new[n:, :n], new[:n, n:] = cross, cross.T
                new[n:, n:] = Gx @ P[:3, :3] @ Gx.T + Gz @ Q @ Gz.T
                mu, P = np.concatenate([mu, m]), new
                continue
            m = known[i] if known is not None else mu[index[i]:index[i] + 3]
            c, s = np.cos(mu[2]), np.sin(mu[2])
            dx, dy_ = m[:2] - mu[:2]
            H = np.zeros((3, len(mu)))
            H[:, :3] = [[-c, -s, -s * dx + c * dy_], [s, -c, -c * dx - s * dy_], [0, 0, -1]]
            if known is None:
                j = index[i]
                H[:, j:j + 3] = [[c, s, 0], [-s, c, 0], [0, 0, 1]]
            v = z - predict_obs(mu[:3], m)
            v[2] = wrap(v[2])
            S = H @ P @ H.T + Q
            if v @ np.linalg.solve(S, v) > cfg["gate_chi2_3dof"]:
                rejected += 1
                continue
            G = P @ H.T @ np.linalg.inv(S)
            mu = mu + G @ v
            mu[2] = wrap(mu[2])
            I = np.eye(len(mu)) - G @ H
            P = I @ P @ I.T + G @ Q @ G.T
            used += 1
        X[k] = mu[:3]
    for k in range(first - 1, -1, -1):  # relocal: run odometry backwards before the first marker
        ds, dy = odo["ds"][k], odo["dyaw"][k]
        yaw = wrap(X[k + 1, 2] - dy)
        mid = yaw + dy / 2
        X[k] = [X[k + 1, 0] - ds * np.cos(mid), X[k + 1, 1] - ds * np.sin(mid), yaw]
    markers = dict(known) if known is not None else {i: mu[j:j + 3].copy() for i, j in index.items()}
    return X, markers, {"updates": used, "gated_out": rejected, "first_fix_s": float(odo["t"][first] - odo["t"][0])}


def graph(odo, cfg, X0, M0, fixed=False):
    """Batch optimisation of all poses (and markers unless fixed) with robust loss."""
    K, ids = len(X0), sorted(M0)
    slot = {i: 3 * K + 3 * n for n, i in enumerate(ids)}
    obs = [(k, o) for k in range(K) for o in odo["obs"][k] if o["id"] in M0]
    nvar = 3 * K + (0 if fixed else 3 * len(ids))
    nres = 3 * (K - 1) + 3 * len(obs) + (0 if fixed else 3)
    p0 = np.concatenate([X0.ravel()] + ([] if fixed else [M0[i] for i in ids]))
    ds, dyaw = odo["ds"], odo["dyaw"]
    so = np.array([odo_sigma(a, b, cfg) for a, b in zip(ds, dyaw)])
    sz = np.array([obs_sigma(o, cfg) for _, o in obs]).reshape(-1, 3)
    Z = np.array([o["z"] for _, o in obs]).reshape(-1, 3)
    ok = np.array([k for k, _ in obs], int)
    mi = np.array([ids.index(o["id"]) for _, o in obs], int)
    Mfix = np.array([M0[i] for i in ids]).reshape(-1, 3)

    def res(p):
        X = p[:3 * K].reshape(K, 3)
        M = Mfix if fixed else p[3 * K:].reshape(-1, 3)
        d = X[1:, :2] - X[:-1, :2]
        mid = X[:-1, 2] + dyaw / 2
        c, s = np.cos(mid), np.sin(mid)
        r_odo = np.stack([c * d[:, 0] + s * d[:, 1] - ds, -s * d[:, 0] + c * d[:, 1],
                          wrap(X[1:, 2] - X[:-1, 2] - dyaw)], 1) / so
        out = [r_odo.ravel()]
        if len(ok):
            xo, mo = X[ok], M[mi]
            d = mo[:, :2] - xo[:, :2]
            c, s = np.cos(xo[:, 2]), np.sin(xo[:, 2])
            pred = np.stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1], mo[:, 2] - xo[:, 2]], 1)
            r = Z - pred
            r[:, 2] = wrap(r[:, 2])
            out.append((r / sz).ravel())
        if not fixed:
            out.append((X[0] - X0[0]) / 1e-4)  # gauge: pin the first pose
        return np.concatenate(out)

    A = lil_matrix((nres, nvar), dtype=int)
    for k in range(K - 1):
        A[3 * k:3 * k + 3, 3 * k:3 * k + 6] = 1
    for n, (k, o) in enumerate(obs):
        row = 3 * (K - 1) + 3 * n
        A[row:row + 3, 3 * k:3 * k + 3] = 1
        if not fixed:
            A[row:row + 3, slot[o["id"]]:slot[o["id"]] + 3] = 1
    if not fixed:
        A[nres - 3:, :3] = 1
    sol = least_squares(res, p0, jac_sparsity=A, loss="soft_l1", f_scale=2.0, x_scale="jac", max_nfev=150)
    X = sol.x[:3 * K].reshape(K, 3)
    M = M0 if fixed else {i: sol.x[slot[i]:slot[i] + 3] for i in ids}
    return X, M, {"iterations": int(sol.nfev), "converged": bool(sol.success), "marker_factors": len(obs)}
