"""Four drawings, one for each line of work. Each is simulated: see the docstrings."""
import math

import numpy as np

from field import heat, level_line
from style import AMBER, ICE, MUTED, NIGHT, ROSE, VIOLET, WHITE, gradient, line, mix, svg

W, H = 420, 420
CX, CY = 210, 164
ZOOM = 1.14


def card(title, note, css, art, glow, corner, defs="", spin=0):
    """glow lights the centre of the card, corner tints its top right."""
    defs += gradient("glow", [(0, glow, .85), (.55, glow, .3), (1, glow, 0)], "radial")
    defs += gradient("corner", [(0, corner, .55), (1, corner, 0)], "radial")
    defs += gradient("floor", [(0, NIGHT, 0), (.55, NIGHT, .85), (1, NIGHT, .95)], x1=0, x2=0, y1=0, y2=1)
    css += f"@keyframes orbit{{0%{{transform:rotate(0) scale(.92)}}50%{{transform:rotate({spin / 2:g}deg) scale(1.08)}}100%{{transform:rotate({spin:g}deg) scale(.92)}}}}\n"
    css += f".o{{transform-origin:{CX}px {CY}px;animation:orbit {72 if abs(spin) == 360 else 24}s {'linear' if spin else 'ease-in-out'} infinite}}\n"
    css += "@keyframes breathe{50%{opacity:.6}}.b{animation:breathe 9s ease-in-out infinite}\n"
    body = f'''<circle class="b" cx="{CX}" cy="182" r="270" fill="url(#glow)"/>
<circle cx="{W}" cy="0" r="300" fill="url(#corner)"/>
<g fill="none" stroke-linecap="round" stroke-linejoin="round" transform="translate({CX} 182) scale({ZOOM}) translate({-CX} {-CY})"><g class="o">{art}</g></g>
<rect y="{H - 96}" width="{W}" height="96" fill="url(#floor)"/>
<text x="24" y="{H - 40}" font-size="22" font-weight="600">{title}</text>
<text x="24" y="{H - 18}" font-size="14.5" style="fill:{MUTED}">{note}</text>'''
    return svg(W, H, f"{title}: {note}", css, body, defs)


def depth(seed):
    """Tukey's halfspace depth. For each direction, draw the line that cuts off a
    share alpha of the points. No depth region is drawn: the lines leave it empty."""
    rng = np.random.default_rng(seed)
    n, dirs, cycle, reach = 260, 90, 16, 146
    a = rng.normal(size=(n, 2))
    p = np.stack([a[:, 0] * 46, a[:, 1] * 27 + 13 * (a[:, 0] ** 2 - 1)], 1)
    turn = rng.uniform(0, 2 * np.pi)
    p = p @ np.array([[math.cos(turn), math.sin(turn)], [-math.sin(turn), math.cos(turn)]])
    p = p[np.linalg.norm(p, axis=1) < reach]
    p = (p - p.mean(0)) * 122 / np.linalg.norm(p - p.mean(0), axis=1).max()
    css = "@keyframes in{0%{opacity:0}1.5%{opacity:1}72%{opacity:1}80%,100%{opacity:0}}\n"
    css += f".l{{animation:in {cycle}s linear infinite both}}\n"
    # Points leave the centre on a damped spring and are pulled back at the end.
    frames = "0%{transform:translate(calc(var(--x)*-1px),calc(var(--y)*-1px))}"
    for k in range(1, 21):
        t = k * .1
        off = -math.exp(-2.6 * t) * math.cos(7 * t)
        frames += f"{100 * t / cycle:.2f}%{{transform:translate(calc(var(--x)*{off:.3f}px),calc(var(--y)*{off:.3f}px))}}"
    css += f"@keyframes toss{{{frames}88%{{transform:none;animation-timing-function:cubic-bezier(.7,0,1,.6)}}100%{{transform:translate(calc(var(--x)*-1px),calc(var(--y)*-1px))}}}}\n"
    css += f".t{{animation:toss {cycle}s linear infinite}}\n"
    art = "".join(f'<circle class="t" style="--x:{x:.1f};--y:{y:.1f}" cx="{CX + x:.1f}" cy="{CY + y:.1f}" r="1.7" fill="{WHITE}" fill-opacity=".75"/>' for x, y in p)
    for alpha, colour, o, length in ((.02, VIOLET, .75, 74), (.12, ROSE, .6, 62), (.3, AMBER, .8, 34)):
        for k in range(dirs):
            t = 2 * math.pi * k / dirs
            u = np.array([math.cos(t), math.sin(t)])
            q = float(np.quantile(p @ u, 1 - alpha))
            half = min(length, math.sqrt(max(0, reach**2 - q * q)))
            v = np.array([-u[1], u[0]])
            # Centre each line on the point where it touches the depth region.
            h = 2 * math.pi / dirs
            touch = float(np.quantile(p @ (u + h * v), 1 - alpha) - np.quantile(p @ (u - h * v), 1 - alpha)) / (2 * h)
            room = math.sqrt(max(0, reach**2 - q * q)) - half
            touch = max(-room, min(room, touch))
            d = line([(CX, CY) + q * u + (touch - half) * v, (CX, CY) + q * u + (touch + half) * v])
            art += f'<path class="l" style="animation-delay:{1.4 + cycle * .2 * k / dirs:.2f}s" d="{d}" stroke="{colour}" stroke-width=".7" stroke-opacity="{o}"/>'
    return card("Tukey depth", "halfspaces envelop the multivariate median", css, art, "#25165c", "#5e1f4c", spin=-360)


def volatility(seed):
    """Functional GARCH(1,1). Each ring is a trading day and the angle is the time of day:
    sigma_t^2 = delta + alpha(y_{t-1}^2) + beta(sigma_{t-1}^2), where alpha and beta are
    kernel operators, so a shock at one time of day spreads to nearby times the day after."""
    rng = np.random.default_rng(seed)
    m, days, cycle = 90, 44, 26
    u = 2 * np.pi * np.arange(m) / m
    gap = 1 - np.cos(u[:, None] - u[None])
    kernel = lambda width: (lambda k: k / k.sum(1, keepdims=True))(np.exp(-gap / width))
    alpha, beta, smooth = .3 * kernel(.05), .64 * kernel(.02), kernel(.03)
    delta = .05 * (1 + .5 * np.cos(u))
    var, curves = np.ones(m), []
    for t in range(200 + days):
        eta = smooth @ rng.standard_t(5, m)
        eta /= math.sqrt((smooth[0] ** 2).sum() * 5 / 3)
        var = delta + alpha @ (var * eta**2) + beta @ var
        curves.append(np.sqrt(var))
    curves = np.array(curves[-days:])
    level = curves.mean(1)
    rank = level.argsort().argsort() / (days - 1)
    bump = (curves - np.median(curves)) / np.quantile(abs(curves - np.median(curves)), .97)
    r = 122 * (1 + .3 * np.tanh(bump))
    css = f"@keyframes grow{{0%{{transform:scale(.02);opacity:0}}12%{{opacity:1}}78%{{opacity:.85}}100%{{transform:scale(1.32);opacity:0}}}}\n"
    css += f".g{{transform-origin:{CX}px {CY}px;animation:grow {cycle}s linear infinite}}\n"
    art = ""
    for j in range(days):
        ring = line(np.stack([CX + r[j] * np.cos(u), CY + r[j] * np.sin(u)], 1), True)
        c = heat(.12 + .74 * rank[j])
        still = (j + 1) / days * 1.2
        art += (f'<path class="g" style="animation-delay:{-cycle * j / days:.2f}s" transform="translate({CX} {CY}) scale({still:.3f}) translate({-CX} {-CY})" '
                f'd="{ring}" stroke="{c}" stroke-width="{1 + 1.3 * rank[j]:.1f}" fill="{c}" fill-opacity=".022" vector-effect="non-scaling-stroke"/>')
    return card("Functional volatility", "each ring a trading day, shocks ripple outward", css, art, "#1a1550", "#5a2440", spin=360)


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
    """Avellaneda-Stoikov market making as a collision experiment, seen from the mid price.
    The plates are the bid and ask, incoming sparks are trades that hit them, the core is
    the inventory, and the outer ring is the profit. Inventory pushes both plates sideways."""
    rng = np.random.default_rng(seed)
    n, gamma, k, sigma, rate, cycle, busy = 240, .1, 1.5, 2.0, 62.0, 20, 18.0
    dt, mid, q, cash = 1 / n, 100.0, 0, 0.0
    bid, ask, inv, wealth, fills = [], [], [], [], []
    for i in range(n + 1):
        left = 1 - i * dt
        skew = -q * gamma * sigma**2 * left
        half = gamma * sigma**2 * left / 2 + math.log(1 + gamma / k) / gamma
        b, a = half - skew, half + skew          # distances from the mid price
        bid.append(b), ask.append(a), inv.append(q), wealth.append(cash + q * mid)
        if i == n:
            break
        if rng.random() < rate * math.exp(-k * b) * dt:
            q, cash = q + 1, cash - (mid - b)
            fills.append((i, "bid"))
        if rng.random() < rate * math.exp(-k * a) * dt:
            q, cash = q - 1, cash + mid + a
            fills.append((i, "ask"))
        mid += sigma * math.sqrt(dt) * rng.choice((-1, 1))
    sec = lambda i: busy * i / n + .6
    pct = lambda s: f"{100 * max(0, min(cycle, s)) / cycle:.2f}%"
    place = lambda d: 34 + 46 * d                # price distance to pixels

    # Each plate is a mass on a damped spring, pulled to its quote and kicked by every fill.
    css, art = "", ""
    for cloud, side, quotes, sign in ((ICE, "bid", bid, -1), (ROSE, "ask", ask, 1)):
        hits = {i for i, s in fills if s == side}
        pos, vel, frames, where = place(quotes[0]), 0.0, "", []
        h = busy / n
        for i in range(n + 1):
            for _ in range(5):
                vel += (90 * (place(quotes[i]) - pos) - 9 * vel) * h / 5
                pos += vel * h / 5
            where.append(pos)
            if i in hits:
                vel -= 95
            if i % 2 == 0:
                frames += f"{pct(sec(i))}{{transform:translateX({sign * pos:.1f}px)}}"
        start = f"translateX({sign * where[0]:.1f}px)"
        css += f"@keyframes {side}{{0%{{transform:{start}}}{frames}100%{{transform:{start}}}}}.{side}{{transform:{start};animation:{side} {cycle}s linear infinite}}\n"
        # The rest of the order book: fainter shells behind the quote.
        shells = "".join(
            f'<path d="M{CX - sign * (30 - 3 * j) + sign * 13 * j},{CY - 74 - 6 * j}Q{CX + sign * (14 + 16 * j)},{CY} {CX - sign * (30 - 3 * j) + sign * 13 * j},{CY + 74 + 6 * j}" '
            f'stroke="{cloud}" stroke-width="{4.2 if j == 0 else 1 + rng.random() * 2.4:.1f}" stroke-opacity="{1 if j == 0 else .42 - .055 * j:.2f}"/>' for j in range(7))
        glow = f'<path d="M{CX - sign * 30},{CY - 74}Q{CX + sign * 14},{CY} {CX - sign * 30},{CY + 74}" stroke="{cloud}" stroke-width="15" stroke-opacity=".2"/>'
        art += f'<g class="{side}">{glow}{shells}</g>'
        for f, i in enumerate(sorted(hits)):
            y = float(np.clip(rng.normal(0, 30), -58, 58))
            edge = sign * (where[i] - 8 - 22 * (y / 74) ** 2)
            t = sec(i)
            far = sign * 190
            css += (f"@keyframes {side[0]}{f}{{0%,{pct(t - .8)}{{transform:translate({far}px,{2.1 * y:.0f}px) scaleX(5);opacity:0;animation-timing-function:cubic-bezier(.5,0,1,.6)}}"
                    f"{pct(t - .6)}{{opacity:1}}{pct(t)}{{transform:translate({edge:.0f}px,{y:.0f}px) scaleX(3);opacity:1}}"
                    f"{pct(t + .45)}{{transform:translate(0,0) scaleX(1);opacity:.9}}{pct(t + .5)},100%{{transform:translate(0,0);opacity:0}}}}\n"
                    f"@keyframes {side[0]}r{f}{{0%,{pct(t - .02)}{{transform:translate({edge:.0f}px,{y:.0f}px) scale(.1);opacity:0}}{pct(t)}{{opacity:1}}"
                    f"{pct(t + .9)},100%{{transform:translate({edge:.0f}px,{y:.0f}px) scale(1);opacity:0}}}}\n")
            art += (f'<circle class="k" style="animation-name:{side[0]}{f}" cx="{CX}" cy="{CY}" r="2.6" fill="{mix(cloud, WHITE, .5)}"/>'
                    f'<circle class="k" style="animation-name:{side[0]}r{f}" cx="{CX}" cy="{CY}" r="24" stroke="{cloud}" stroke-width="1.6"/>')
    css += f".k{{opacity:0;transform-origin:{CX}px {CY}px;animation-duration:{cycle}s;animation-timing-function:linear;animation-iteration-count:infinite}}\n"

    # Inventory: the core swells with the position, cool when long and warm when short.
    def core(name, sign):
        frames = "".join(f"{pct(sec(i))}{{transform:scale({.35 + .3 * min(5, max(0, sign * inv[i])):.2f});opacity:{1 if sign * inv[i] > 0 else .0}}}" for i in range(0, n + 1, 3))
        return f"@keyframes {name}{{{frames}100%{{transform:scale(.35);opacity:0}}}}.{name}{{transform-origin:{CX}px {CY}px;animation:{name} {cycle}s linear infinite}}\n"
    css += core("long", 1) + core("short", -1)
    top = max(max(wealth), 1)
    gain = "".join(f"{pct(sec(i))}{{stroke-dashoffset:{1 - max(0, wealth[i]) / top:.3f}}}" for i in range(0, n + 1, 4))
    css += f"@keyframes gain{{0%{{stroke-dashoffset:1}}{gain}96%{{opacity:1}}100%{{stroke-dashoffset:{1 - max(0, wealth[-1]) / top:.3f};opacity:0}}}}.gain{{stroke-dasharray:1;animation:gain {cycle}s linear infinite}}\n"
    defs = (gradient("lg", [(0, WHITE), (.3, ICE, .8), (1, ICE, 0)], "radial") + gradient("sg", [(0, WHITE), (.3, ROSE, .8), (1, ROSE, 0)], "radial")
            + gradient("pl", [(0, VIOLET), (.5, ROSE), (1, AMBER)], x1=0, x2=1, y1=1, y2=0))
    art = (f'<circle cx="{CX}" cy="{CY}" r="146" stroke="{WHITE}" stroke-opacity=".09" stroke-width="3"/>'
           f'<circle class="gain" pathLength="1" cx="{CX}" cy="{CY}" r="146" stroke="url(#pl)" stroke-width="3.4" transform="rotate(-90 {CX} {CY})"/>'
           f'<path d="M{CX},{CY - 128}V{CY + 128}" stroke="{WHITE}" stroke-opacity=".16" stroke-dasharray="1 6"/>'
           f'<circle class="long" cx="{CX}" cy="{CY}" r="30" fill="url(#lg)"/><circle class="short" cx="{CX}" cy="{CY}" r="30" fill="url(#sg)"/>'
           f'<circle cx="{CX}" cy="{CY}" r="3.5" fill="{WHITE}"/>{art}')
    return card("Market making", "trades collide with my quotes, inventory pushes back", css, art, "#231440", "#5c2a1c", defs)
