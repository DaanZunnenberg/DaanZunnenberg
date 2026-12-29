"""An endless zoom through an admissible sequence of partitions.

Generic chaining bounds E sup X_t by a multiple of
    gamma_2(T, d) = inf sup_t sum_n 2^(n/2) diam(A_n(t)),
where (A_n) are increasingly fine partitions with |A_n| <= 2^(2^n), and A_n(t) is the
cell that holds t. The camera follows one t. A cell of A_0, A_1, A_2 is cut into
4, 4 and 16 cells, so the partitions have at most 1, 4, 16 and 256 cells.
The centre pi_n(t) of A_n(t) stands for t at level n. Every stage starts from the point the
previous one ended with, so the steps pi_0(t), pi_1(t), ... join up into the chain of t.
The bars are the terms of the sum for this t, measured from the cells on screen.

Behind the cells is the process itself: a Gaussian field that is a sum over scales.
Entering a cell adds the next, finer term, just as chaining writes X_t as a sum of
increments along the chain. Light runs along the level lines of the field.

The last cell is a regular hexagon, like the first, so the zoom closes on itself.
Cells are thrown outwards on a damped spring.
"""
import math

import numpy as np

from field import gaussian, heat, level_line
from style import AMBER, MUTED, NIGHT, ROSE, VIOLET, WHITE, gradient, line, mix, svg

W, H = 840, 520
C = np.array([548.0, 260.0])      # where the camera looks
RADIUS, HEX = 262, 236            # size of a cell that fills the view
STAGE, STAGES = 6.0, 3
TOTAL = STAGE * STAGES
SPLIT, ZOOM = .25, 2.7            # seconds into a stage: cells burst, camera dives
PIECES = [4, 4, 16]
PALETTE = [("#2a1f78", VIOLET), ("#6d1f55", ROSE), ("#7a3a1e", AMBER)]
LAST = STAGES - 1
ROOT = "#070a1c"


def clip(poly, seeds, k):
    """Voronoi cell of seed k inside a convex polygon."""
    poly = [np.array(p, float) for p in poly]
    near = np.argsort(np.linalg.norm(seeds - seeds[k], axis=1))[1:40]
    for j in near:
        normal, mid = seeds[j] - seeds[k], (seeds[j] + seeds[k]) / 2
        side = [float((p - mid) @ normal) for p in poly]
        new = []
        for a, b, sa, sb in zip(poly, poly[1:] + poly[:1], side, side[1:] + side[:1]):
            if sa <= 0:
                new.append(a)
            if (sa < 0) != (sb < 0):
                new.append(a + (b - a) * sa / (sa - sb))
        poly = new
    return np.array(poly)


def centroid(p):
    q = np.roll(p, -1, 0)
    cross = p[:, 0] * q[:, 1] - q[:, 0] * p[:, 1]
    return ((p + q) * cross[:, None]).sum(0) / (3 * cross.sum())


def area(p):
    q = np.roll(p, -1, 0)
    return abs((p[:, 0] * q[:, 1] - q[:, 0] * p[:, 1]).sum()) / 2


def inside(poly, x):
    q = np.roll(poly, -1, 0)
    s = (q[:, 0] - poly[:, 0]) * (x[1] - poly[:, 1]) - (q[:, 1] - poly[:, 1]) * (x[0] - poly[:, 0])
    return (s >= 0).all() or (s <= 0).all()


def diameter(p):
    return np.linalg.norm(p[:, None] - p[None], axis=2).max()


def scatter(rng, poly, count, seeds, keep_out=0.0):
    lo, hi = poly.min(0), poly.max(0)
    middle = seeds[0] if len(seeds) else None
    seeds = list(seeds)
    while len(seeds) < count:
        cand = [x for x in rng.uniform(lo, hi, (14, 2))
                if inside(poly, x) and (middle is None or np.linalg.norm(x - middle) > keep_out)]
        if cand:
            gaps = [min((np.linalg.norm(x - s) for s in seeds), default=1) for x in cand]
            seeds.append(cand[int(np.argmax(gaps))])
    return np.array(seeds)


def build(rng):
    """For each stage: the cells, which one is followed, and the map (scale, shift) to the next view."""
    angles = np.pi / 6 + np.pi / 3 * np.arange(6)
    poly = C + HEX * np.stack([np.cos(angles), np.sin(angles)], 1)
    stages, scale = [], 1.0
    terms = [diameter(poly)]
    for n, count in enumerate(PIECES):
        if n < LAST:
            seeds = scatter(rng, poly, count, [])
            for _ in range(2):
                seeds = np.array([centroid(clip(poly, seeds, k)) for k in range(count)])
            cells = [clip(poly, seeds, k) for k in range(count)]
            shape = [area(c) / diameter(c) ** 2 for c in cells]
            pick = int(rng.choice(np.argsort(shape)[count // 2:]))
            mid = centroid(cells[pick])
            zoom = RADIUS / np.linalg.norm(cells[pick] - mid, axis=1).max()
        else:
            # A seed with six neighbours on a regular hexagon has a regular hexagon as its cell.
            gap = math.sqrt(area(poly) / count * 2 / math.sqrt(3))
            around = gap * np.stack([np.cos(angles + np.pi / 6), np.sin(angles + np.pi / 6)], 1)
            edge = np.roll(poly, -1, 0) - poly
            edge = np.stack([-edge[:, 1], edge[:, 0]], 1) / np.linalg.norm(edge, axis=1)[:, None]
            room = lambda m: min(((m + a - poly) * edge).sum(1).min() for a in around)      # to the border
            turn = np.linspace(0, 2 * np.pi, 48, endpoint=False)
            mid = max((centroid(poly) + .8 * gap * np.array([np.cos(a), np.sin(a)]) for a in turn), key=room)
            ring = mid + around
            seeds = scatter(rng, poly, count, [mid, *ring], 1.45 * gap)
            for _ in range(3):      # even out the other cells
                seeds[7:] = [centroid(clip(poly, seeds, k)) for k in range(7, count)]
            cells = [clip(poly, seeds, k) for k in range(count)]
            pick = 0
            zoom = HEX / (gap / math.sqrt(3))
        stages.append(dict(poly=poly, cells=cells, centres=[centroid(c) for c in cells],
                           pick=pick, zoom=zoom, shift=C - zoom * mid))
        scale *= zoom
        poly = zoom * cells[pick] + C - zoom * mid
        terms.append(2 ** ((n + 1) / 2) * diameter(poly) / scale)
    return stages, np.array(terms) / terms[0]


def compose(a, b):
    """a after b, for maps x -> s x + t."""
    return a[0] * b[0], a[0] * b[1] + a[1]


def inverse(a):
    return 1 / a[0], -a[1] / a[0]


def camera(stages):
    """Samples (time, map) of the camera, as maps from the first view to the screen."""
    views = [(1.0, np.zeros(2))]
    for s in stages:
        views.append(compose((s["zoom"], s["shift"]), views[-1]))
    out = []
    for n in range(STAGES):
        (s0, t0), (s1, t1) = views[n], views[n + 1]
        # What each view looks at. Interpolating it in 1/s gives a straight dive.
        look0, look1 = (C - t0) / s0, (C - t1) / s1
        for u in [0] + list(np.linspace(ZOOM, STAGE, 41)[:-1]):
            f = max(0, (u - ZOOM) / (STAGE - ZOOM))
            f = f**3 * (10 - 15 * f + 6 * f * f)
            s = s0 * (s1 / s0) ** f
            look = look1 + (look0 - look1) * (1 / s - 1 / s1) / (1 / s0 - 1 / s1)
            out.append((n * STAGE + u, (s, C - s * look)))
    out.append((TOTAL, views[-1]))
    return views, out


def percent(t):
    return f"{100 * t / TOTAL:.3f}".rstrip("0").rstrip(".") + "%"


def draw(seed):
    rng = np.random.default_rng(seed)
    stages, terms = build(rng)
    views, cam = camera(stages)
    css, defs, art = "", "", ""

    def follow(name, local, start=0, fade=True):
        """Keyframes for a layer drawn in its own coordinates. It is hidden before its stage
        starts, and fades while the camera dives through the last stage, to close the loop."""
        full = compose(cam[-1][1], local)[0]
        frames = ""
        for t, c in cam:
            s, (x, y) = compose(c, local)
            show = f"{max(0, min(1, (.9 - s / full) / .5)) if fade else 1:.2f}"
            frames += f"{percent(t)}{{transform:matrix({s:.5g},0,0,{s:.5g},{x:.5g},{y:.5g});opacity:{show};visibility:{'visible' if float(show) and t >= start else 'hidden'}}}"
        s, (x, y) = local
        return (f"@keyframes {name}{{{frames}}}\n.{name}{{transform:matrix({s:.5g},0,0,{s:.5g},{x:.5g},{y:.5g});"
                f"animation:{name} {TOTAL:g}s linear infinite}}\n")

    # A damped spring, x'' = -k (x - 1) - c x', released at the split.
    def spring(t, k=70.0, c=7.5):
        w = math.sqrt(k - c * c / 4)
        return 1 - math.exp(-c * t / 2) * (math.cos(w * t) + c / (2 * w) * math.sin(w * t))

    for n in range(STAGES):
        t0 = n * STAGE + SPLIT
        frames = f"0%,{percent(t0)}{{opacity:0;transform:translate(calc(var(--x)*1px),calc(var(--y)*1px)) scale(.1)}}"
        for k in range(1, 19):
            t = k * .085
            v = spring(t)
            frames += (f"{percent(t0 + t)}{{opacity:1;transform:translate(calc(var(--x)*{1 - v:.3f}px),calc(var(--y)*{1 - v:.3f}px)) "
                       f"scale({.1 + .9 * v:.3f})}}")
        css += f"@keyframes b{n}{{{frames}100%{{opacity:1;transform:none}}}}\n"
        css += f".b{n}{{transform-box:fill-box;transform-origin:center;animation:b{n} {TOTAL:g}s linear infinite}}\n"
        a, b = n * STAGE + 1.2, n * STAGE + 2.1
        css += (f"@keyframes l{n}{{0%,{percent(a)}{{stroke-dashoffset:1;opacity:0}}{percent(a + .05)}{{opacity:1}}{percent(b)}{{stroke-dashoffset:0;opacity:1}}"
                f"{percent(n * STAGE + (4.2, 3.2)[n == LAST])}{{stroke-dashoffset:0;opacity:1}}{percent(n * STAGE + (5.2, 4.4)[n == LAST])},100%{{stroke-dashoffset:0;opacity:0}}}}\n")
        css += f".l{n}{{stroke-dasharray:1;animation:l{n} {TOTAL:g}s ease-in-out infinite}}\n"
        dark, light = PALETTE[n]
        for v in range(4):
            defs += gradient(f"g{n}{v}", [(0, mix(dark, light, .2 + .2 * v)), (1, mix(dark, NIGHT, .55 - .12 * v))],
                             x1=0, y1=0, x2=1, y2=1)

    def cell(n, k, cls):
        s = stages[n]
        c, mid = s["cells"][k], s["centres"][k]
        inset = (1.6, 1.6, 1.4)[n]
        size = np.linalg.norm(c - mid, axis=1).max()
        d = line(mid + (c - mid) * (1 - inset / size), True)
        chosen = k == s["pick"]
        fill = ROOT if chosen and n == LAST else f"url(#g{n}{(k * 7 + k // 5) % 4})"
        edge = PALETTE[n][1]
        width = (1.6, 1.4, 1.1)[n]
        away = centroid(s["poly"]) - mid
        extra = f' class="b{n}" style="--x:{away[0]:.1f};--y:{away[1]:.1f}"' if cls else ""
        return f'<path{extra} d="{d}" fill="{fill}" fill-opacity="{1 if chosen and n == LAST else .3}" stroke="{edge}" stroke-width="{width}" stroke-opacity=".85" stroke-linejoin="round"/>'

    xs, ys = np.arange(150, W + 22, 9.0), np.arange(-20, H + 24, 9.0)
    grid = np.stack(np.meshgrid(xs, ys), -1)
    waves = [gaussian(rng, 74) for _ in PIECES]

    def process(n, p):
        """The field in the coordinates of view n: the new term plus the coarser ones."""
        if n < 0:
            return 0
        fine = waves[n](p)
        back = stages[n - 1]
        return fine + (1.1 * process(n - 1, (p - back["shift"]) / back["zoom"]) if n else 0)

    css += "@keyframes stream{to{stroke-dashoffset:-520}}.s{stroke-dasharray:16 114;animation:stream 15s linear infinite}.q{animation-duration:23s;stroke-dasharray:7 58}\n"

    def ground(n, s):
        """Filled level sets of the field, clipped to the cell in view, with light running along them."""
        nonlocal css, defs
        a, b = n * STAGE, n * STAGE + 1.4
        end = f"{percent(a + 4.1)}{{opacity:1}}{percent(a + 5.2)},100%{{opacity:0}}" if n == LAST else "100%{opacity:1}"
        css += f"@keyframes z{n}{{0%,{percent(a)}{{opacity:0}}{percent(b)}{{opacity:1}}{end}}}\n.z{n}{{animation:z{n} {TOTAL:g}s infinite}}\n"
        defs += f'<clipPath id="p{n}"><path d="{line(s["poly"], True)}"/></clipPath>'
        z = process(n, grid)
        out = f'<path d="{line(s["poly"], True)}" fill="{ROOT}"/>'
        levels = np.quantile(z, np.linspace(.08, .985, 11))
        for i, v in enumerate(levels):
            c = heat(.78 * i / (len(levels) - 1))
            defs += f'<path id="q{n}{i}" d="{level_line(xs, ys, z, v)}"/>'
            out += (f'<use href="#q{n}{i}" fill="{c}" fill-opacity="{.05 + .011 * i:.3f}" stroke="{c}" stroke-opacity=".45" stroke-width=".8"/>'
                    f'<use href="#q{n}{i}" class="s{" q" if i % 2 else ""}" stroke="{mix(c, WHITE, .45)}" stroke-width="2"/>')
        return f'<g class="z{n}"><g clip-path="url(#p{n})">{out}</g></g>'

    # The first view sits inside the last one, enlarged.
    last = stages[LAST]
    around = np.argsort([np.linalg.norm(c - last["centres"][0]) for c in last["centres"]])[:26]
    css += follow("outer", (last["zoom"], last["shift"]))
    art += '<g class="outer">' + "".join(cell(LAST, int(k), False) for k in around) + "</g>\n"
    for n, s in enumerate(stages):
        css += follow(f"v{n}", inverse(views[n]), n * STAGE, n < LAST)
        order = [k for k in range(PIECES[n]) if k != s["pick"]] + [s["pick"]]
        body = "".join(cell(n, k, True) for k in order)
        body = ground(n, s) + body
        hub = centroid(s["poly"])
        thin = (1, 1, .9)[n]
        for k in order:
            mid = s["centres"][k]
            if k == s["pick"]:
                continue
            body += f'<path class="l{n}" pathLength="1" d="{line([hub, mid])}" stroke="{WHITE}" stroke-opacity=".4" stroke-width="{thin}"/>'
        art += f'<g class="v{n}" fill="none" stroke-linecap="round">{body}</g>\n'

    # The chain itself, in the coordinates of the first view. It stays while the camera dives,
    # with links, points and labels of constant size on the screen.
    chain = [centroid(stages[0]["poly"])]
    for n, s in enumerate(stages):
        scale, shift = views[n]
        chain.append((s["centres"][s["pick"]] - shift) / scale)
    css += follow("chain", (1.0, np.zeros(2)), fade=False)
    for name, rule in (("halo", "stroke-width:{:.4g}"), ("link", "stroke-width:{:.4g}"), ("same", "transform:scale({:.4g})")):
        size = {"halo": 14, "link": 4.2, "same": 1}[name]
        css += (f"@keyframes {name}{{" + "".join(f"{percent(t)}{{{rule.format(size / c[0])}}}" for t, c in cam) + "}\n"
                f".{name}{{{rule.format(size)};animation:{name} {TOTAL:g}s linear infinite}}\n")
    label = lambda n: f'<tspan class="i">\u03c0</tspan><tspan font-size=".7em" dy=".3em">{n}</tspan><tspan dy="-.21em">(</tspan><tspan class="i">t</tspan>)'
    colours = [WHITE] + [mix(light, WHITE, .35) for _, light in PALETTE]
    links = points = steps = ""
    for n, p in enumerate(chain):
        reach = (n - 1) * STAGE + 2.1 if n else .7            # when the chain gets to this point
        css += (f"@keyframes c{n}{{0%,{percent(reach)}{{opacity:0;visibility:hidden}}{percent(reach + .3)},96%{{opacity:1;visibility:visible}}"
                f"99%,100%{{opacity:0;visibility:hidden}}}}\n.c{n}{{animation:c{n} {TOTAL:g}s linear infinite}}\n")
        points += (f'<g class="c{n}"><g transform="translate({p[0]:.2f} {p[1]:.2f})"><g class="same"><circle r="13" fill="{colours[n]}" fill-opacity=".25"/>'
                   f'<circle r="6.5" fill="{colours[n]}"/><text x="13" y="-12" font-size="18" stroke="{NIGHT}" stroke-width="4" stroke-opacity=".75" '
                   f'stroke-linejoin="round" paint-order="stroke">{label(n)}</text></g></g></g>')
        x = 40 + 51 * n
        steps += f'<text class="c{n}" x="{x}" y="386" font-size="16">{label(n)}</text>'
        if n:
            css += (f"@keyframes k{n}{{0%,{percent(reach - .9)}{{stroke-dashoffset:1;opacity:0}}{percent(reach - .85)}{{opacity:1}}"
                    f"{percent(reach)},96%{{stroke-dashoffset:0;opacity:1}}99%,100%{{stroke-dashoffset:0;opacity:0}}}}\n"
                    f".k{n}{{stroke-dasharray:1;animation:k{n} {TOTAL:g}s ease-in-out infinite}}\n")
            q = chain[n - 1]
            d = f"M{q[0]:.2f} {q[1]:.2f}L{p[0]:.2f} {p[1]:.2f}"
            links += "".join(f'<g class="{name}"><path class="k{n}" pathLength="1" d="{d}" stroke="{colours[n]}" stroke-opacity="{o}"/></g>'
                             for name, o in (("halo", .28), ("link", 1)))
            steps += f'<path class="c{n}" d="M{x - 16} 381h11m-4 -3.5l4 3.5l-4 3.5" fill="none" stroke="{colours[n]}" stroke-width="1.5" stroke-linecap="round"/>'
    chain_art = f'<g class="chain" fill="none" stroke-linecap="round">{links}{points}</g>'

    # Read-out: the terms 2^(n/2) diam(A_n(t)), relative to diam(T).
    up = lambda v: f'<tspan font-size=".68em" dy="-.45em">{v}</tspan><tspan dy=".306em" font-size="1em">\u200b</tspan>'
    down = lambda v: f'<tspan font-size=".68em" dy=".3em">{v}</tspan><tspan dy="-.204em" font-size="1em">\u200b</tspan>'
    hud = ""
    scale = 190 / max(terms)
    for n, term in enumerate(terms):
        y = 168 + 46 * n
        t0 = max(0, (n - 1) * STAGE + SPLIT) if n else 0
        frames = f"0%,{percent(t0)}{{transform:scaleX(0)}}" if n else "0%{transform:scaleX(0)}"
        frames += "".join(f"{percent(t0 + .085 * k)}{{transform:scaleX({spring(.085 * k):.3f})}}" for k in range(1, 19))
        css += f"@keyframes h{n}{{{frames}97%{{transform:scaleX(1)}}100%{{transform:scaleX(0)}}}}\n"
        css += f".h{n}{{transform-box:fill-box;transform-origin:left;animation:h{n} {TOTAL:g}s linear infinite}}\n"
        first = "0%" if n == 0 else f"0%,{percent(t0)}"
        css += f"@keyframes o{n}{{{first}{{opacity:.28}}{percent(t0 + .4)},97%{{opacity:1}}100%{{opacity:.28}}}}\n.o{n}{{animation:o{n} {TOTAL:g}s linear infinite}}\n"
        colour = WHITE if n == 0 else PALETTE[n - 1][1]
        cells = (1, 4, 16, 256)[n]
        hud += (f'<g class="o{n}"><text x="40" y="{y}" font-size="16"><tspan class="i">n</tspan> = {n}</text>'
                f'<text x="230" y="{y}" font-size="14" text-anchor="end" style="fill:{MUTED}">{"at most " if n else ""}{cells} cell{"s" if n else ""}</text></g>'
                f'<rect class="h{n}" x="40" y="{y + 9}" width="{max(3, scale * term):.1f}" height="6" rx="3" fill="{colour}"/>')
    defs += gradient("shade", [(0, NIGHT, .97), (.62, NIGHT, .86), (1, NIGHT, 0)], x1=0, x2=1, y1=0, y2=0)
    defs += gradient("vig", [(.45, NIGHT, 0), (1, NIGHT, .9)], "radial", gradientUnits="userSpaceOnUse", cx=C[0], cy=C[1], r=430)
    body = f'''{art}<rect width="{W}" height="{H}" fill="url(#vig)"/>
{chain_art}
<rect width="410" height="{H}" fill="url(#shade)"/>
<text x="40" y="62" font-size="29" font-weight="600">Generic chaining</text>
<text x="40" y="88" font-size="15" style="fill:{MUTED}">one point <tspan class="i">t</tspan> of a Gaussian field, through</text>
<text x="40" y="107" font-size="15" style="fill:{MUTED}">an admissible sequence of partitions</text>
{hud}
<text x="40" y="360" font-size="15" style="fill:{MUTED}">Each level adds a link to the chain of <tspan class="i">t</tspan>.</text>
{steps}
<text x="40" y="{H - 82}" font-size="15" style="fill:{MUTED}">The bars show 2{up("n/2")} \u0394(<tspan class="i">A</tspan>{down("n")}(<tspan class="i">t</tspan>)).</text>
<text x="40" y="{H - 40}" font-size="19"><tspan class="i">\u03b3</tspan>{down("2")}(<tspan class="i">T</tspan>, <tspan class="i">d</tspan>) = inf sup{down('<tspan class="i">t</tspan>∈<tspan class="i">T</tspan>')} \u03a3{down('<tspan class="i">n</tspan>≥0')} 2{up("n/2")} \u0394(<tspan class="i">A</tspan>{down("n")}(<tspan class="i">t</tspan>))</text>'''
    return svg(W, H, "Generic chaining: a zoom through an admissible sequence of partitions", css, body, defs)
