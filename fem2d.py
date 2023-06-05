import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve


def make_rect_tri_mesh(nx: int, ny: int, Lx: float = 1.0, Ly: float = 1.0):
    xs = np.linspace(0.0, Lx, nx + 1)
    ys = np.linspace(0.0, Ly, ny + 1)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    coords = np.column_stack([X.ravel(), Y.ravel()])

    def idx(i, j):
        return i * (ny + 1) + j

    tris = []
    for i in range(nx):
        for j in range(ny):
            n00 = idx(i, j)
            n10 = idx(i + 1, j)
            n01 = idx(i, j + 1)
            n11 = idx(i + 1, j + 1)
            tris.append([n00, n10, n11])
            tris.append([n00, n11, n01])
    return coords, np.array(tris, dtype=int)


def solve_anisotropic_2d(nx: int, ny: int, K_tensor: np.ndarray, f_func, robin_h: float = 0.0, T_inf: float = 0.0):
    coords, tris = make_rect_tri_mesh(nx, ny)
    n_nodes = coords.shape[0]
    rows, cols, vals = [], [], []
    F = np.zeros(n_nodes)

    for tri in tris:
        pts = coords[tri]
        x1, y1 = pts[0]
        x2, y2 = pts[1]
        x3, y3 = pts[2]
        area2 = (x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1)
        area = 0.5 * abs(area2)
        b = np.array([y2 - y3, y3 - y1, y1 - y2]) / area2
        c = np.array([x3 - x2, x1 - x3, x2 - x1]) / area2
        G = np.vstack([b, c])  # 2 x 3 gradient matrix
        Ke = area * (G.T @ K_tensor @ G)
        xc, yc = pts.mean(axis=0)
        Fe = (area / 3.0) * f_func(xc, yc) * np.ones(3)

        for a in range(3):
            F[tri[a]] += Fe[a]
            for d in range(3):
                rows.append(tri[a])
                cols.append(tri[d])
                vals.append(Ke[a, d])

    A = sparse.coo_matrix((vals, (rows, cols)), shape=(n_nodes, n_nodes)).tolil()

    # Apply Robin convection on x = 1 edge if requested, Dirichlet=0 on remaining boundary
    eps = 1e-12
    if robin_h > 0.0:
        right_nodes = [i for i, (x, y) in enumerate(coords) if abs(x - 1.0) < eps]
        right_nodes.sort(key=lambda i: coords[i, 1])
        for k in range(len(right_nodes) - 1):
            n1, n2 = right_nodes[k], right_nodes[k + 1]
            L_edge = abs(coords[n2, 1] - coords[n1, 1])
            Me = (robin_h * L_edge / 6.0) * np.array([[2.0, 1.0], [1.0, 2.0]])
            A[n1, n1] += Me[0, 0]; A[n1, n2] += Me[0, 1]
            A[n2, n1] += Me[1, 0]; A[n2, n2] += Me[1, 1]
            F[n1] += 0.5 * robin_h * L_edge * T_inf
            F[n2] += 0.5 * robin_h * L_edge * T_inf

    for i, (x, y) in enumerate(coords):
        on_dirichlet = (abs(x) < eps) or (abs(y) < eps) or (abs(y - 1.0) < eps) or (robin_h <= 0.0 and abs(x - 1.0) < eps)
        if on_dirichlet:
            A[i, :] = 0.0
            A[i, i] = 1.0
            F[i] = 0.0

    sol = spsolve(A.tocsc(), F)
    return coords, tris, sol
