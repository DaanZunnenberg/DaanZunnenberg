"""Gaussian random fields and their level lines."""
import numpy as np

from style import AMBER, ROSE, VIOLET, WHITE, line, mix


def gaussian(rng, scale, features=300):
    """A stationary Gaussian field with squared-exponential covariance (random Fourier features)."""
    k = rng.normal(size=(features, 2)) / scale
    phase = rng.uniform(0, 2 * np.pi, features)
    return lambda p: np.sqrt(2 / features) * np.cos(np.asarray(p) @ k.T + phase).sum(-1)


def heat(t):
    """Dusk colours for a height t in [0, 1]."""
    stops = ["#2a3fa8", VIOLET, ROSE, AMBER, WHITE]
    i = min(3, int(t * 4))
    return mix(stops[i], stops[i + 1], t * 4 - i)


def level_line(xs, ys, z, level):
    """Closed boundary of {z > level} by marching squares, with the high side on the left."""
    z = z.copy()
    z[0], z[-1], z[:, 0], z[:, -1] = (z.min() - 1,) * 4
    links, where = {}, {}
    up = z > level
    mixed = (up[:-1, :-1].astype(int) + up[1:, :-1] + up[:-1, 1:] + up[1:, 1:]) % 4 != 0
    for j, i in np.argwhere(mixed):
        c = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)]
        cut = []
        for a, b in zip(c, c[1:] + c[:1]):
            if up[a[1], a[0]] != up[b[1], b[0]]:
                a, b = sorted((a, b))
                za, zb = z[a[1], a[0]], z[b[1], b[0]]
                s = (level - za) / (zb - za)
                where[a, b] = (xs[a[0]] + s * (xs[b[0]] - xs[a[0]]), ys[a[1]] + s * (ys[b[1]] - ys[a[1]]))
                cut.append((a, b))
        for a, b in zip(cut[::2], cut[1::2]):
            links.setdefault(a, []).append(b)
            links.setdefault(b, []).append(a)
    seen, out = set(), []
    for start in links:
        if start in seen:
            continue
        run, keys, node = [], [], start
        while node is not None:
            seen.add(node)
            run.append(where[node])
            keys.append(node)
            node = next((n for n in links[node] if n not in seen), None)
        if len(run) < 5:
            continue
        (ax, ay), (bx, by) = run[0], run[1]
        (i0, j0), (i1, j1) = keys[0]
        high = (i0, j0) if up[j0, i0] else (i1, j1)
        side = (bx - ax) * (ys[high[1]] - ay) - (by - ay) * (xs[high[0]] - ax)
        out.append(line(run if side < 0 else run[::-1], True))
    return "".join(out)
