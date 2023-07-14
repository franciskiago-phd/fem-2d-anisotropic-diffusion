import numpy as np
from fem2d import solve_anisotropic_2d


def test_anisotropic_manufactured_convergence():
    K = np.array([[2.0, 0.5], [0.5, 1.0]])
    # u = sin(pi x) sin(pi y) -> -div(K grad u) = (Kxx + Kyy)*pi^2 sin(pi x) sin(pi y) - 2*Kxy*pi^2 cos(pi x) cos(pi y)
    f = lambda x, y: (
        3.0 * (np.pi ** 2) * np.sin(np.pi * x) * np.sin(np.pi * y)
        - 1.0 * (np.pi ** 2) * np.cos(np.pi * x) * np.cos(np.pi * y)
    )
    u_ex = lambda x, y: np.sin(np.pi * x) * np.sin(np.pi * y)

    c1, _, u1 = solve_anisotropic_2d(12, 12, K, f)
    c2, _, u2 = solve_anisotropic_2d(24, 24, K, f)
    e1 = np.sqrt(np.mean((u1 - u_ex(c1[:, 0], c1[:, 1])) ** 2))
    e2 = np.sqrt(np.mean((u2 - u_ex(c2[:, 0], c2[:, 1])) ** 2))
    assert e2 < e1 * 0.35
    assert e2 < 3e-3


def test_robin_boundary_heating_increases_interior_temperature():
    K = np.eye(2)
    f = lambda x, y: 0.0
    _, _, u_cold = solve_anisotropic_2d(16, 16, K, f, robin_h=10.0, T_inf=0.0)
    coords, _, u_hot = solve_anisotropic_2d(16, 16, K, f, robin_h=10.0, T_inf=50.0)
    assert np.max(u_hot) > 10.0
    assert np.max(np.abs(u_cold)) < 1e-12
