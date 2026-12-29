"""Four drawings, one for each line of work. Each is simulated: see the docstrings."""
import math

import numpy as np

from field import heat, level_line
from style import AMBER, ICE, MUTED, NIGHT, ROSE, VIOLET, WHITE, gradient, line, mix, svg

W, H = 420, 420
CX, CY = 210, 164
ZOOM = 1.14


def card(title, note, css, art, glow, corner, defs="", sway=True):
    """glow lights the centre of the card, corner tints its top right."""
    defs += gradient("glow", [(0, glow, .85), (.55, glow, .3), (1, glow, 0)], "radial")
    defs += gradient("corner", [(0, corner, .55), (1, corner, 0)], "radial")
    defs += gradient("floor", [(0, NIGHT, 0), (.55, NIGHT, .85), (1, NIGHT, .95)], x1=0, x2=0, y1=0, y2=1)
    if sway:
        css += "@keyframes orbit{50%{transform:scale(1.08)}}\n"
        css += f".o{{transform-origin:{CX}px {CY}px;animation:orbit 24s ease-in-out infinite}}\n"
    css += "@keyframes breathe{50%{opacity:.6}}.b{animation:breathe 9s ease-in-out infinite}\n"
    body = f'''<circle class="b" cx="{CX}" cy="182" r="270" fill="url(#glow)"/>
<circle cx="{W}" cy="0" r="300" fill="url(#corner)"/>
<g fill="none" stroke-linecap="round" stroke-linejoin="round" transform="translate({CX} 182) scale({ZOOM}) translate({-CX} {-CY})"><g class="o">{art}</g></g>
<rect y="{H - 96}" width="{W}" height="96" fill="url(#floor)"/>
<text x="24" y="{H - 40}" font-size="22" font-weight="600">{title}</text>
<text x="24" y="{H - 18}" font-size="14.5" style="fill:{MUTED}">{note}</text>'''
    return svg(W, H, f"{title}: {note}", css, body, defs)


def depth(seed):
    """Tukey's halfspace depth, D(x) = min over halfspaces H containing x of the share of
    points in H. The regions {D >= alpha} are intersections of halfspaces, hence convex, and
    are stacked by depth. Points float at their own depth. The blade is a halfspace boundary
    rolling around one region, and the summit is the Tukey median."""
    rng = np.random.default_rng(seed)
    n, dirs, turn, layers, rise, squash = 300, 180, 40, 15, 13.5, .42
    a = rng.normal(size=(n, 2))
    p = np.stack([a[:, 0] * 46, a[:, 1] * 27 + 15 * (a[:, 0] ** 2 - 1)], 1)
    p -= np.median(p, 0)
    p *= 150 / np.quantile(np.linalg.norm(p, axis=1), .985)
    p = p[np.linalg.norm(p, axis=1) < 172]
    angle = 2 * np.pi * np.arange(dirs) / dirs
    u = np.stack([np.cos(angle), np.sin(angle)], 1)
    height = p @ u.T                                    # point, direction
    D = ((height[None] >= height[:, None] - 1e-9).mean(1)).min(1)

    def region(alpha):
        poly = [np.array(c, float) for c in ((-400, -400), (400, -400), (400, 400), (-400, 400))]
        for v, q in zip(u, np.quantile(height, 1 - alpha, axis=0)):
            side = [float(c @ v) - q for c in poly]
            new = []
            for c, d, sc, sd in zip(poly, poly[1:] + poly[:1], side, side[1:] + side[:1]):
                if sc <= 0:
                    new.append(c)
                if (sc < 0) != (sd < 0):
                    new.append(c + (d - c) * sc / (sc - sd))
            poly = new
            if len(poly) < 3:
                return None
        return np.array(poly)

    lo, hi = .5 / n, .5
    for _ in range(18):                                 # largest alpha with a non-empty region
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if region(mid) is not None else (lo, mid)
    levels = np.linspace(.012, lo * .985, layers)
    shapes = [region(v) for v in levels]
    median = shapes[-1].mean(0)
    floor = CY + 88

    # Layers rise on a damped spring, hold, and fold again. Each starts a little later.
    css = ""
    for j in range(layers):
        top = -rise * j
        frames = "".join(f"{4 + .35 * j + 1.1 * k:.2f}%{{transform:translateY({top * (1 - math.exp(-.32 * k) * math.cos(.95 * k)):.1f}px)}}" for k in range(15))
        css += f"@keyframes u{j}{{0%{{transform:none}}{frames}84%{{transform:translateY({top:.1f}px);animation-timing-function:cubic-bezier(.6,0,.3,1)}}97%,100%{{transform:none}}}}\n"
        css += f".u{j}{{transform:translateY({top:.1f}px);animation:u{j} {turn / 2}s linear infinite}}\n"
    css += f"@keyframes spin{{to{{transform:rotate(360deg)}}}}.y{{animation:spin {turn}s linear infinite}}\n"
    css += "@keyframes dash{to{stroke-dashoffset:-1}}.j{stroke-dasharray:.12 .88;animation:dash 7s linear infinite}\n"
    css += "@keyframes beam{50%{opacity:.35}}.m{animation:beam 4s ease-in-out infinite}\n"
    which = np.clip(np.searchsorted(levels, D, "right") - 1, 0, layers - 1)
    art = ""
    for j, poly in enumerate(shapes):
        c = heat(.02 + .9 * j / (layers - 1))
        d = line(poly, True)
        stars = "".join(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{1.7 + .05 * j:.2f}"/>' for x, y in p[which == j])
        art += (f'<g class="u{j}"><g transform="translate({CX} {floor}) scale(1 {squash})"><g class="y">'
                f'<path d="{d}" fill="{c}" fill-opacity="{.13 + .017 * j:.3f}" stroke="{c}" stroke-width="{1 + .05 * j:.2f}" stroke-opacity=".9"/>'
                f'<path class="j" style="animation-delay:{-.6 * j:.1f}s" pathLength="1" d="{d}" stroke="{WHITE}" stroke-width="2.4" stroke-opacity=".8"/>'
                f'<g fill="{mix(c, WHITE, .55)}">{stars}</g></g></g></g>\n')
    # The blade: a vertical plane touching one region, seen in the same projection.
    j0 = 5
    q = np.quantile(height, 1 - levels[j0], axis=0)
    frames = []
    for f in range(73):
        k = int(round(2 * dirs * f / 72)) % dirs
        v, w = u[k], np.array([-u[k][1], u[k][0]])
        touch = shapes[j0][(shapes[j0] @ v).argmax()] @ w
        r = 2 * np.pi * f / 72
        rot = np.array([[math.cos(r), -math.sin(r)], [math.sin(r), math.cos(r)]])
        e = [rot @ (q[k] * v + (touch + s * 92) * w) for s in (-1, 1)]
        (x1, y1), (x2, y2) = [(CX + x, floor + squash * y) for x, y in e]
        frames.append(f"M{x1:.1f} {y1:.1f}L{x2:.1f} {y2:.1f}L{x2:.1f} {y2 - 104:.1f}L{x1:.1f} {y1 - 104:.1f}Z")
    art += (f'<path d="{frames[0]}" fill="url(#blade)" stroke="{ICE}" stroke-opacity=".55" stroke-width=".9">'
            f'<animate attributeName="d" dur="{turn}s" repeatCount="indefinite" values="{";".join(frames)}"/></path>')
    art += (f'<g class="u{layers - 1}"><g transform="translate({CX} {floor}) scale(1 {squash})"><g class="y"><g transform="translate({median[0]:.1f} {median[1]:.1f})">'
            f'<circle class="m" r="26" fill="url(#star)"/><circle r="4.5" fill="{WHITE}"/></g></g></g></g>')
    defs = (gradient("blade", [(0, ICE, .02), (1, ICE, .3)], x1=0, x2=0, y1=0, y2=1)
            + gradient("star", [(0, WHITE, .95), (.3, AMBER, .6), (1, AMBER, 0)], "radial"))
    return card("Tukey depth", "halfspaces carve nested regions around the median", css, art, "#25165c", "#5e1f4c", defs, sway=False)


def volatility(seed):
    """Functional GARCH(1,1), sigma_t^2 = delta + alpha(y_{t-1}^2) + beta(sigma_{t-1}^2), with
    kernel operators alpha and beta. Angle is the time of day and radius is the age of the
    day: today is born in the centre and every day moves outwards, its height the volatility
    curve. A shock at one time of day is a splash that spreads while it travels.
    The innovations repeat, which makes the recursion converge to a periodic path."""
    rng = np.random.default_rng(seed)
    m, days, rings, cycle, squash = 48, 22, 18, 24, .46
    u = 2 * np.pi * np.arange(m) / m
    gap = 1 - np.cos(u[:, None] - u[None])
    kernel = lambda width: (lambda k: k / k.sum(1, keepdims=True))(np.exp(-gap / width))
    alpha, beta, smooth = .34 * kernel(.05), .56 * kernel(.03), kernel(.02)
    eta = rng.standard_t(4, (days, m)) @ smooth.T
    eta /= eta.std()
    var, curves = np.ones(m), []
    for t in range(12 * days):
        var = .08 + alpha @ (var * eta[t % days] ** 2) + beta @ var
        curves.append(np.sqrt(var))
    s = np.array(curves[-days:])
    s = np.clip((s - np.quantile(s, .03)) / (np.quantile(s, .995) - np.quantile(s, .03)), 0, 1.15)
    floor = CY + 48
    css, art = "", ""
    css += "@keyframes dash{to{stroke-dashoffset:-1}}.j{stroke-dasharray:.05 .45;animation:dash 6s linear infinite}\n"
    defs = ""
    # Far halves from the outside in, then near halves from the inside out, so that ridges hide what is behind.
    half = m // 2
    order = [(j, 1) for j in range(rings - 1, -1, -1)] + [(j, 0) for j in range(rings)]
    for j, back in order:
        age = j / (rings - 1)
        radius = 12 + 154 * age ** .92
        lift = 124 * (1 - .62 * age)
        idx = (np.arange(half + 1) + (half if back else 0)) % m      # angle 0..pi is the near side
        ex, ey = CX + radius * np.cos(u[idx]), floor + squash * radius * np.sin(u[idx])
        base = "L".join(f"{x:.0f} {y:.0f}" for x, y in zip(ex[::-3], ey[::-3]))
        crest, sheet = [], []
        for f in range(days + 1):
            top = "M" + "L".join(f"{x:.0f} {y:.1f}" for x, y in zip(ex, ey - lift * s[(f - j) % days][idx]))
            crest.append(top)
        c = heat(.93 * (1 - age) ** 1.15)
        move = lambda v: f'<animate attributeName="d" dur="{cycle}s" repeatCount="indefinite" values="{";".join(v)}"/>'
        if not back:
            defs += gradient(f"v{j}", [(0, c, .55), (.6, mix(c, NIGHT, .6), .5), (1, NIGHT, .55)], x1=0, x2=0, y1=0, y2=1)
        sheet = [t + "L" + base + "Z" for t in crest]
        art += f'<path d="{sheet[0]}" fill="url(#v{j})">{move(sheet)}</path>'
        art += f'<path d="{crest[0]}" stroke="{c}" stroke-width="{1.9 - .9 * age:.2f}" stroke-opacity="{1 - .35 * age:.2f}">{move(crest)}</path>'
        if j % 5 == 2:
            art += (f'<path class="j" style="animation-delay:{-1.7 * j:.1f}s" pathLength="1" d="{crest[0]}" stroke="{WHITE}" stroke-width="2.2" stroke-opacity=".75">{move(crest)}</path>')
        art += "\n"
        if j == 0 and not back:
            css += "@keyframes beam{50%{opacity:.4}}.m{animation:beam 2s ease-in-out infinite}\n"
    defs += gradient("star", [(0, WHITE, .95), (.3, AMBER, .5), (1, ROSE, 0)], "radial")
    art = f'<ellipse class="m" cx="{CX}" cy="{floor}" rx="80" ry="58" fill="url(#star)" opacity=".55"/>' + art
    return card("Functional volatility", "a shock to today\u2019s curve ripples into the days after", css, art, "#1a1550", "#5a2440", defs, sway=False)


def stationarity(seed):
    """A two-dimensional Langevin diffusion dX = -grad U dt + rotation dt + s dW in a potential
    with three wells, and its occupation measure. It keeps coming back, so it is stationary."""
    rng = np.random.default_rng(seed)
    cycle, steps, dt = 20, 15000, .004
    a0 = rng.uniform(0, 2 * np.pi)
    wells = 1.25 * np.stack([np.cos(a0 + 2 * np.pi * np.arange(3) / 3), np.sin(a0 + 2 * np.pi * np.arange(3) / 3)], 1)
    x, track = wells[0].copy(), []
    noise = rng.normal(size=(steps, 2)) * math.sqrt(dt) * .82
    for k in range(steps):
        w = np.exp(-((x - wells) ** 2).sum(1) / .5)
        pull = 2.6 * (w[:, None] * (wells - x)).sum(0) - .32 * x
        x = x + (pull + .55 * np.array([-x[1], x[0]])) * dt + noise[k]
        track.append(x)
    xy = np.array(track) * 68 + (CX, CY)
    # Occupation measure: time spent near each place.
    xs, ys = np.arange(CX - 170, CX + 171, 7.0), np.arange(CY - 170, CY + 171, 7.0)
    count, _, _ = np.histogram2d(xy[:, 1], xy[:, 0], [np.append(ys, ys[-1] + 7) - 3.5, np.append(xs, xs[-1] + 7) - 3.5])
    bell = np.exp(-np.arange(-6, 7) ** 2 / 7.0)
    for axis in (0, 1):
        count = np.apply_along_axis(lambda v: np.convolve(v, bell / bell.sum(), "same"), axis, count)
    css = "@keyframes stream{to{stroke-dashoffset:-260}}.s{stroke-dasharray:12 53;animation:stream 13s linear infinite}\n"
    css += f"@keyframes fill{{0%{{opacity:.1}}80%,94%{{opacity:1}}100%{{opacity:.1}}}}.f{{animation:fill {cycle}s linear infinite}}\n"
    css += f"@keyframes walk{{0%{{stroke-dashoffset:1;opacity:1}}90%{{stroke-dashoffset:0;opacity:1}}98%,100%{{stroke-dashoffset:0;opacity:0}}}}.w{{stroke-dasharray:1;animation:walk {cycle}s linear infinite}}\n"
    css += f"@keyframes head{{0%{{stroke-dashoffset:.004}}90%,100%{{stroke-dashoffset:-.996}}}}.h{{stroke-dasharray:.004 2;animation:head {cycle}s linear infinite}}\n"
    bands = ""
    top = count.max()
    for i, share in enumerate(np.linspace(.05, .88, 9)):
        c, d = heat(.8 * i / 8), level_line(xs, ys, count, share * top)
        bands += (f'<path d="{d}" fill="{c}" fill-opacity="{.07 + .015 * i:.3f}" stroke="{c}" stroke-opacity=".5" stroke-width=".8"/>'
                  f'<path class="s" d="{d}" stroke="{mix(c, WHITE, .5)}" stroke-width="1.7"/>')
    way = line(xy[::7])
    art = (f'<g class="f">{bands}</g><path class="w" pathLength="1" d="{way}" stroke="{ICE}" stroke-width=".7" stroke-opacity=".42"/>'
           f'<path class="h" pathLength="1" d="{way}" stroke="{ICE}" stroke-width="9" stroke-opacity=".3"/>'
           f'<path class="h" pathLength="1" d="{way}" stroke="{WHITE}" stroke-width="3.4"/>')
    return card("Stationarity", "a diffusion returns, its occupation measure builds", css, art, "#0b2f4e", "#33206e")


def market(seed):
    """A flight through a limit order book. Each slice is one moment: the cumulative depth on
    the bid side (blue) and the ask side (rose) forms the walls of a canyon, and the mid price
    is the river. The rails are the market maker's quotes around r = s - q gamma sigma^2 (Avellaneda
    and Stoikov), so inventory q pushes both sides one way. Quoting moves between three regimes:
    one tight level, a ladder of price levels, and a deeper ladder when the price is volatile.
    Flares are fills, and a large trade sweeps several rungs."""
    rng = np.random.default_rng(seed)
    slices, sub, cycle = 54, 3, 34
    n, k, rungs, gap = slices * sub, 1.4, 4, .4
    bell = np.exp(-np.arange(-7, 8) ** 2 / 18.0)
    wrap = lambda v: np.convolve(np.concatenate([v[-7:], v, v[:7]]), bell / bell.sum(), "valid")
    # Regimes: distance of the best quote, number of extra rungs, volatility.
    plan = [(.6, 0, .8), (.66, 3, 1.0), (1.25, 3, 1.9), (.66, 2, 1.0), (.6, 0, .8), (1.15, 2, 1.7), (.66, 3, 1.0)]
    start = int(rng.integers(len(plan)))
    stage = [plan[(start + i * len(plan) // n) % len(plan)] for i in range(n)]
    width, extra, vol = [wrap(np.array([float(p[c]) for p in stage])) for c in range(3)]
    active = lambda i, l: min(1.0, max(0.0, extra[i] - l + 1))      # how far rung l is switched on
    q, qs, fills = 0, [], {}
    for i in range(n):
        skew = max(-1.0, min(1.0, .2 * q))
        qs.append(skew)
        for side, sign in (("bid", 1), ("ask", -1)):
            if rng.random() < .36 * math.exp(-k * (width[i] - .6 + .38 * sign * skew)):
                l = 0
                while True:
                    q += sign
                    fills.setdefault(i, []).append((side, l))
                    l += 1
                    if l >= rungs or active(i, l) < .6 or rng.random() > .5:
                        break
    walk = np.cumsum(rng.normal(size=n) * vol)
    walk -= np.linspace(0, walk[-1], n)                 # the flight is a loop
    mid, skew = wrap(walk), wrap(np.array(qs))
    mid *= 62 / max(abs(mid).max(), 1)

    # Depth on a price ladder, changing smoothly from slice to slice.
    levels = 13
    noise = rng.gamma(1.6, 1, (n, 2, levels))
    noise = np.stack([np.stack([wrap(noise[:, a, b]) for b in range(levels)], 1) for a in (0, 1)], 1)
    vx, vy, near, far = CX, CY - 34, .42, 8.0           # vanishing point and range of distances
    steps = 26
    dist = lambda t: far + (near - far) * t
    # Slices fade through the inherited fill and stroke opacity. Group opacity would make the
    # browser compose every slice in a layer of its own. Fixed opacities are part of the colour.
    fade = lambda t: "fill-opacity:{0:.2f};stroke-opacity:{0:.2f}".format(min(1, t / .22, (1 - t) / .06))
    alpha = lambda c, o: f"{c}{round(255 * o):02x}"
    grow = "".join(f"{100 * t:.1f}%{{transform:scale({1 / dist(t):.4f});{fade(t)}}}" for t in np.linspace(0, 1, steps) ** .55)
    css = f"@keyframes fly{{{grow}}}.s{{transform-origin:{vx}px {vy}px;animation:fly {cycle}s linear infinite}}\n"
    hit = (far - 1.7) / (far - near)                    # flares go off as they pass this point
    css += (f"@keyframes flare{{0%,{100 * hit - 5:.1f}%{{transform:scale(.25);opacity:.8}}{100 * hit:.1f}%{{transform:scale(1.5);opacity:1}}"
            f"{100 * hit + 4:.1f}%,100%{{transform:scale(.6);opacity:.55}}}}.x{{transform-box:fill-box;transform-origin:center;animation:flare {cycle}s ease-out infinite}}\n")
    css += (f"@keyframes shock{{0%,{100 * hit - 1:.1f}%{{transform:scale(.05);opacity:0;visibility:hidden}}{100 * hit:.1f}%{{opacity:1;visibility:visible}}{100 * hit + 6:.1f}%,100%{{transform:scale(1);opacity:0;visibility:hidden}}}}"
            f".r{{transform-box:fill-box;transform-origin:center;animation:shock {cycle}s ease-out infinite}}\n")
    css += f"@keyframes bank{{from{{transform:rotate(-5deg) translateX(9px)}}to{{transform:rotate(5deg) translateX(-9px)}}}}.o2{{transform-origin:{vx}px {vy}px;animation:bank 9s ease-in-out infinite alternate}}\n"
    unit, deck = 74, 138                                # pixels per price step at distance 1, height of the camera
    scale = .35 + .11 * np.arange(levels)

    def quote(i, sign, l):
        """Screen position of rung l: resting on the book wall once it is beyond the best price."""
        away = sign * unit * (width[i] + gap * l) - unit * .38 * skew[i]
        cum = np.concatenate([[0], np.cumsum(noise[i, 0 if sign < 0 else 1] * scale)])
        climb = np.interp((abs(away) - unit * 1.05) / 31 + .5, np.arange(levels + 1), cum)
        return vx + mid[i] * 1.5 + away, vy + deck - 12 - 15 * climb

    art = ""
    for i in range(n):
        delay = -cycle * i / n                          # larger i is closer to the viewer
        still = far + (near - far) * (i + .5) / n
        x0, y0 = vx + mid[i] * 1.5, vy + deck
        body = ""
        if i % sub == 0:
            for a, sign, c in ((0, -1, ICE), (1, 1, ROSE)):
                cum = np.cumsum(noise[i, a] * scale)
                pts, y = [], 0.0
                x = x0 + sign * unit * 1.05
                pts.append((x, y0))
                for b in range(levels):                 # a staircase: price levels and resting volume
                    pts.append((x, y0 - 15 * cum[b]))
                    x += sign * 31
                    pts.append((x, y0 - 15 * cum[b]))
                d = line(pts)
                body += (f'<path d="{d}V{y0:.0f}Z" fill="url(#w{a})" /><path d="{d}" stroke="{alpha(c, .7)}" stroke-width="2"/>')
            body += f'<path d="M{x0 - unit * 1.05:.0f},{y0:.0f}H{x0 + unit * 1.05:.0f}" stroke="{alpha(VIOLET, .5)}" stroke-width="1.4"/>'
        for sign, c in ((-1, ICE), (1, ROSE)):
            spots = [(*quote(i, sign, l), active(i, l)) for l in range(rungs)]
            spots = [p for p in spots if p[2] > .05]
            if i % sub == 0 and len(spots) > 1:         # rungs join the rails into a ladder
                body += (f'<path d="{line([p[:2] for p in spots])}" stroke="{alpha(mix(c, WHITE, .6), .75 * spots[1][2])}" stroke-width="2.6"/>')
            for l, (xr, yr, on) in enumerate(spots):
                body += (f'<circle cx="{xr:.1f}" cy="{yr:.1f}" r="{(4.8 - .5 * l) * on:.1f}" fill="{mix(c, WHITE, .45 - .08 * l)}"/>')
        body += f'<circle cx="{x0:.1f}" cy="{y0 - 3:.0f}" r="5.4" fill="{AMBER}"/>'
        for side, l in fills.get(i, []):
            xr, yr = quote(i, -1 if side == "bid" else 1, l)
            c = ICE if side == "bid" else ROSE
            body += (f'<circle class="x" style="animation-delay:{delay:.2f}s" cx="{xr:.1f}" cy="{yr:.0f}" r="30" fill="url(#h{side})"/>'
                     f'<circle class="r" style="animation-delay:{delay:.2f}s" cx="{xr:.1f}" cy="{yr:.0f}" r="62" stroke="{c}" stroke-width="3.5"/>')
        art += f'<g class="s" style="animation-delay:{delay:.2f}s" transform="translate({vx} {vy}) scale({1 / still:.3f}) translate({-vx} {-vy})">{body}</g>\n'
    defs = (gradient("w0", [(0, ICE, .3), (1, ICE, .02)], x1=0, x2=0, y1=0, y2=1) + gradient("w1", [(0, ROSE, .3), (1, ROSE, .02)], x1=0, x2=0, y1=0, y2=1)
            + gradient("hbid", [(0, WHITE), (.3, ICE, .75), (1, ICE, 0)], "radial") + gradient("hask", [(0, WHITE), (.3, ROSE, .75), (1, ROSE, 0)], "radial")
            + gradient("sun", [(0, "#ffd9a0", .8), (.3, AMBER, .35), (.65, ROSE, .12), (1, ROSE, 0)], "radial"))
    art = f'<circle cx="{vx}" cy="{vy}" r="120" fill="url(#sun)"/><g class="o2">{art}</g>'
    return card("Market making", "laddered quotes, deeper in volatile markets", css, art, "#231440", "#5c2a1c", defs, sway=False)
