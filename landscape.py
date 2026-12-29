"""The header: chaining on a moving random landscape.

The terrain is a Gaussian field that moves in time, X_s = cos(a_s) A + sin(a_s) B with
A and B independent copies, damped towards the viewer. T is a set of 256 points on it,
with nested nets T_0, ..., T_5 of 1, 3, 8, 24, 72 and 256 points, so |T_n| <= 2^(2^n).
One chain is drawn, for the maximum t over T. It jumps from pi_n(t), the point of T_n
closest to t, to pi_{n+1}(t), so every jump starts where the previous one landed.
"""
import numpy as np

from style import AMBER, ICE, MUTED, NIGHT, ROSE, VIOLET, WHITE, appear, gradient, mix, svg, trace

W, H, CYCLE = 840, 500, 20
HORIZON, FOCAL, EYE = 212, 420, .72        # projection
ROWS, COLS, FRAMES = 42, 76, 12
SWAY, SWING = .1, .5                       # camera movement, field movement
Z = 1.02 * (4.6 / 1.02) ** (np.arange(ROWS) / (ROWS - 1))   # depth of each ridge
SIZES = [1, 3, 8, 24, 72, 256]


def layout(rng):
    sx = np.linspace(-85, W + 85, COLS)
    x = (sx[None] - W / 2) * Z[:, None] / FOCAL
    z = np.repeat(Z[:, None], COLS, 1)
    grid = np.stack([x, z], -1)
    A, B = [np.cos(grid @ (rng.normal(size=(300, 2)) / .5).T + rng.uniform(0, 2 * np.pi, 300)).sum(-1) for _ in range(2)]
    turn = 2 * np.pi * np.arange(FRAMES + 1) / FRAMES
    X = np.cos(SWING * np.sin(turn))[:, None, None] * A + np.sin(SWING * np.sin(turn))[:, None, None] * B
    t = np.clip((X - A.min()) / (A.max() - A.min()), 0, 1.04)
    near = np.clip((z - .9) / 1.0, 0, 1)
    h = .98 * (t * (.22 + .78 * near * near * (3 - 2 * near))) ** 2.1
    sy = HORIZON + (EYE - h) * FOCAL / z
    px = sx[None, None] + (SWAY * FOCAL / z)[None] * np.sin(turn + 1)[:, None, None]

    ok = np.argwhere((sx[None] > 90) & (sx[None] < W - 90) & (z > 1.3) & (z < 3.9))
    where = lambda c: np.stack([x[c[:, 0], c[:, 1]], z[c[:, 0], c[:, 1]]], 1)
    T = [ok[h[0][ok[:, 0], ok[:, 1]].argmax()]]
    while len(T) < 256:
        cand = ok[rng.integers(len(ok), size=30)]
        gap = np.linalg.norm((where(cand)[:, None] - where(np.array(T))[None]) / where(cand)[:, None, 1:], axis=2).min(1)
        T.append(cand[gap.argmax()])
    T = np.array(T)
    value, P = h[:, T[:, 0], T[:, 1]], where(T)
    order = [int(value[0].argmin())]        # T_0 is the lowest point, then farthest points
    dist = np.linalg.norm(P - P[order[0]], axis=1)
    while len(order) < 256:
        order.append(int(dist.argmax()))
        dist = np.minimum(dist, np.linalg.norm(P - P[order[-1]], axis=1))
    T, P, value = T[order], P[order], value[:, order]
    top = int(value[0].argmax())
    path = [int(np.linalg.norm(P[:size] - P[top], axis=1).argmin()) for size in SIZES]
    path = [p for i, p in enumerate(path) if i == 0 or p != path[i - 1]]
    pt = np.stack([px[:, T[:, 0], T[:, 1]], sy[:, T[:, 0], T[:, 1]]], -1)       # frame, point, xy
    steady = (value.argmax(1) == top).all()                                      # the maximum stays put
    return px, sy, T, top, path, pt, steady


def good(px, sy, top, path, pt, steady):
    """A clear view: the summit stands out, and the jumps are visible and mostly shrink."""
    x, y = pt[0][top]
    if not (steady and len(path) >= 5 and 490 < x < 700 and 122 < pt[:, top, 1].min() and y < 185
            and sy[:, :, px[0, 0] < 380].min() > 196):
        return False
    way = pt[:, path]
    jump = np.linalg.norm(np.diff(way, axis=1), axis=2).mean(0)
    return (jump.argmax() == 0 and jump[0] > 200 and jump.min() > 13 and (np.diff(jump) > 0).sum() <= 1
            and way[:, 0, 0].min() > 60 and way[..., 0].max() < W - 40 and way[..., 1].max() < H - 90)


def draw(seed, still=False):
    for attempt in range(5000):
        px, sy, T, top, path, pt, steady = layout(np.random.default_rng([seed, attempt]))
        if good(px, sy, top, path, pt, steady):
            break
    else:
        raise SystemExit("no landscape with a clear chain found")
    rng = np.random.default_rng(seed)
    css, defs, terrain, chains = "", "", "", ""

    def moving(frames):
        """A path's d attribute, plus the animation that carries it through all frames."""
        if still:
            return f'd="{frames[0]}">'
        return (f'd="{frames[0]}"><animate attributeName="d" dur="{CYCLE}s" repeatCount="indefinite" '
                f'values="{";".join(frames)}"/>')

    dot = lambda ids: ["".join(f"M{pt[f][i][0]:.1f} {pt[f][i][1]:.1f}h0" for i in ids) for f in range(FRAMES + 1)]

    def arc(a, b):
        out = []
        for f in range(FRAMES + 1):
            (ax, ay), (bx, by) = pt[f][a], pt[f][b]
            lift = 22 + .32 * np.hypot(bx - ax, by - ay)
            out.append(f"M{ax:.1f} {ay:.1f}Q{(ax + bx) / 2:.1f} {(ay + by) / 2 - lift:.1f} {bx:.1f} {by:.1f}")
        return out

    # Each jump takes less time than the one before, and starts where that one landed.
    spans, start = [], 9
    for hop in range(len(path) - 1):
        spans.append((start, start + 10 * .84**hop))
        start = spans[-1][1] + 1.2
    css += appear("d2", spans[2][0] - 4) + f".d2{{animation:d2 {CYCLE}s infinite}}\n"
    # Each ridge is filled only down to where the next one always covers it.
    skirt = [H + 60] + [min(H + 60, int(sy[:, j - 1].max()) + 6) for j in range(1, ROWS)]
    skirt = [max(skirt[:j + 1][-1], int(sy[:, j].max()) + 6) for j in range(ROWS)]
    for j in range(ROWS - 1, -1, -1):
        far = j / (ROWS - 1)
        base, peak = HORIZON + EYE * FOCAL / Z[j], HORIZON + (EYE - .98) * FOCAL / Z[j]
        where = dict(gradientUnits="userSpaceOnUse", x1=0, x2=0, y1=f"{peak:.0f}")
        defs += gradient(f"s{j}", [(0, WHITE), (.16, AMBER), (.4, ROSE), (.68, VIOLET), (1, mix("#2140a0", "#3a2c78", far))], y2=f"{base:.0f}", **where)
        defs += gradient(f"f{j}", [(0, "#3d1a3c"), (.45, "#170f38"), (1, mix("#04060f", "#150f33", far))], y2=f"{base + 26:.0f}", **where)
        ridge = ["M" + "L".join(f"{x:.0f} {y:.1f}" for x, y in zip(px[f, j], sy[f, j])) + f"V{skirt[j]}H-160Z" for f in range(FRAMES + 1)]
        terrain += (f'<path fill="url(#f{j})" stroke="url(#s{j})" stroke-width="{.7 + .9 / Z[j]:.2f}" '
                    f'stroke-opacity="{.95 - .45 * far:.2f}" {moving(ridge)}</path>')
        ids = [i for i in np.flatnonzero(T[:, 0] == j) if i >= SIZES[2]]
        if ids:
            terrain += f'<path class="d2" stroke="{WHITE}" stroke-opacity=".8" stroke-width="{1.8 + 3 / Z[j]:.1f}" {moving(dot(ids))}</path>\n'

    for n, (colour, r) in enumerate(((AMBER, 7.5), (ICE, 5))):          # the coarse nets T_1 and T_2
        ids = [i for i in range(SIZES[n], SIZES[n + 1]) if i not in path]
        css += appear(f"d{n}", spans[n][0] - 4) + f".d{n}{{animation:d{n} {CYCLE}s infinite}}\n"
        chains += (f'<g class="d{n}" stroke="{colour}"><path stroke-width="{r * 2.6:.1f}" stroke-opacity=".2" {moving(dot(ids))}</path>'
                   f'<path stroke-width="{r}" {moving(dot(ids))}</path></g>\n')
    for hop, (a, b) in enumerate(zip(path, path[1:])):
        way, (begin, end) = moving(arc(a, b)), spans[hop]
        css += trace(f"w{hop}", begin, end) + f".w{hop}{{stroke-dasharray:1;animation:w{hop} {CYCLE}s ease-in-out infinite}}\n"
        thin = .9**hop
        for c, w, o in ((ROSE, 13, .16), (ROSE, 6, .4), ("#ffe3df", 2.4, 1)):
            chains += f'<path class="w{hop}" pathLength="1" stroke="{c}" stroke-width="{w * thin:.1f}" stroke-opacity="{o}" {way}</path>'
        # The jumping point: a dash of length zero that runs along the arc.
        css += (f"@keyframes j{hop}{{0%,{begin:.1f}%{{stroke-dashoffset:0;visibility:hidden}}{begin + .1:.1f}%{{visibility:visible}}"
                f"{end:.1f}%{{stroke-dashoffset:-1;visibility:visible}}{end + .1:.1f}%,100%{{stroke-dashoffset:-1;visibility:hidden}}}}\n"
                f".j{hop}{{stroke-dasharray:0 2;visibility:hidden;animation:j{hop} {CYCLE}s ease-in-out infinite}}\n")
        if not still:
            chains += f'<path class="j{hop}" pathLength="1" stroke="{WHITE}" stroke-width="11" {way}</path>'
    for n, i in enumerate(path[:-1]):                                   # the landing points pi_n(t)
        if n:
            css += appear(f"p{n}", spans[n - 1][1] - .3) + f".p{n}{{animation:p{n} {CYCLE}s infinite}}\n"
        r = 11 * .88**n
        chains += (f'<g class="p{n}" stroke="{AMBER if n == 0 else ROSE}"><path stroke-width="{2.5 * r:.1f}" stroke-opacity=".25" {moving(dot([i]))}</path>'
                   f'<path stroke-width="{r:.1f}" {moving(dot([i]))}</path><path stroke="{WHITE}" stroke-width="{.45 * r:.1f}" {moving(dot([i]))}</path></g>')
    css += appear("peak", spans[-1][1]) + f".peak{{animation:peak {CYCLE}s infinite}}\n"
    css += "@keyframes ring{from{stroke-width:8;stroke-opacity:.7}to{stroke-width:84;stroke-opacity:0}}.ring{animation:ring 2.4s ease-out infinite}\n"
    chains += (f'<g class="peak" stroke="{WHITE}"><path class="ring" stroke-width="60" stroke-opacity=".12" {moving(dot([top]))}</path>'
               f'<path stroke="{AMBER}" stroke-width="30" stroke-opacity=".35" {moving(dot([top]))}</path>'
               f'<path stroke-width="10" {moving(dot([top]))}</path></g>')

    sx0, sy0 = pt[0][top]
    css += "@keyframes cam{0%,30%{transform:scale(1)}56%,86%{transform:scale(1.4)}100%{transform:scale(1)}}\n"
    css += f".cam{{transform-origin:{sx0:.0f}px {sy0 + 30:.0f}px;animation:cam {CYCLE}s cubic-bezier(.45,0,.2,1) infinite}}\n"
    css += "@keyframes sun{0%,30%,100%{transform:scale(1);opacity:.75}56%,86%{transform:scale(1.3);opacity:1}}\n"
    css += f".sun{{transform-origin:{sx0:.0f}px {HORIZON + 26}px;animation:sun {CYCLE}s ease-in-out infinite}}\n"
    css += "@keyframes star{50%{opacity:.15}}.star{animation:star 5s ease-in-out infinite}\n"
    css += "@keyframes veil{from{transform:translateX(-70px) skewX(-8deg)}to{transform:translateX(70px) skewX(10deg)}}.veil{animation:veil 15s ease-in-out infinite alternate}\n"
    stars = "".join(
        f'<circle cx="{rng.uniform(0, W):.0f}" cy="{185 * rng.random() ** 1.4:.0f}" r="{rng.uniform(.4, 1.3):.1f}" '
        f'fill="{WHITE}" fill-opacity="{rng.uniform(.3, .9):.1f}"'
        + (f' class="star" style="animation-delay:{-5 * rng.random():.1f}s"' if i % 2 else "") + "/>" for i in range(100))
    defs += gradient("sky", [(0, "#03040c"), (.42, "#0c1038"), (.72, "#2f1b5e"), (.9, "#7d2f63"), (1, "#c96a4c")], x1=0, x2=0, y1=0, y2=1)
    defs += gradient("sun", [(0, "#ffd9a0", .85), (.22, AMBER, .45), (.55, ROSE, .15), (1, ROSE, 0)], "radial")
    defs += gradient("aur", [(0, ICE, 0), (.5, "#3cc4cf", .26), (1, VIOLET, 0)], "radial")
    defs += gradient("shade", [(0, NIGHT, .8), (1, NIGHT, 0)], x1=0, x2=1, y1=0, y2=0)
    defs += gradient("floor", [(0, NIGHT, 0), (1, NIGHT, .92)], x1=0, x2=0, y1=0, y2=1)
    small = lambda s: f'<tspan font-size="11" dy="4">{s}</tspan>'
    body = f'''<rect width="{W}" height="{HORIZON + 90}" fill="url(#sky)"/>
{stars}
<g class="veil"><ellipse cx="300" cy="86" rx="430" ry="58" fill="url(#aur)" transform="rotate(-8 300 86)"/><ellipse cx="640" cy="52" rx="330" ry="36" fill="url(#aur)" transform="rotate(7 640 52)"/></g>
<circle class="sun" cx="{sx0:.0f}" cy="{HORIZON + 26}" r="240" fill="url(#sun)"/>
<rect width="430" height="{HORIZON + 40}" fill="url(#shade)"/>
<g class="cam" fill="none" stroke-linecap="round">{terrain}{chains}</g>
<rect y="{H - 120}" width="{W}" height="120" fill="url(#floor)"/>
<text x="40" y="70" font-size="42" font-weight="600" letter-spacing="-.4">Daan Zunnenberg</text>
<text class="i" x="41" y="101" font-size="20" style="fill:#ffd2a6">mathematician, ML and AI enthusiast, quant researcher</text>
<text x="41" y="{H - 24}" font-size="17">E sup{small('<tspan class="i">t</tspan>∈<tspan class="i">T</tspan>')}<tspan class="i" dy="-4"> X</tspan>{small('<tspan class="i">t</tspan>')}<tspan dy="-4"> \u224d <tspan class="i">\u03b3</tspan></tspan>{small("2")}<tspan dy="-4">(<tspan class="i">T</tspan>, <tspan class="i">d</tspan>)</tspan></text>
<text x="{W - 40}" y="{H - 24}" text-anchor="end" font-size="15" style="fill:{MUTED}">chaining to the summit of a Gaussian process</text>'''
    return svg(W, H, "Daan Zunnenberg: mathematician, machine learning and AI enthusiast, and quant researcher", css, body, defs)
