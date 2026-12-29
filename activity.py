"""The contribution calendar as a skyline, and the clickable months in the README.

Every column is a day. The curve behind them is the intensity of a count process with
GARCH-type dynamics, N_t | past ~ Poisson(l_t) with l_t = w + a N_{t-1} + b l_{t-1},
fitted by quasi-maximum likelihood. Only publicly visible activity is used.
"""
import calendar
import html
import json
import os
import re
import subprocess
import urllib.request
from collections import defaultdict
from datetime import date
from pathlib import Path

import numpy as np

from field import heat
from style import AMBER, ICE, MUTED, NIGHT, ROSE, VIOLET, WHITE, gradient, line, mix, svg

USER = "DaanZunnenberg"
ROOT = Path(__file__).parent
W, H, CYCLE = 840, 400, 26
WEEK, DAY = np.array([13.3, .5]), np.array([-6.2, 8.6])      # steps on the ground, to the right and to the viewer
CORNER = np.array([98.0, 262.0])
TALL, SWEEP = 128, .1                                         # tallest column, seconds per week


def calendar_days():
    """(date, count) for the past year, from the public calendar."""
    request = urllib.request.Request(f"https://github.com/users/{USER}/contributions", headers={"User-Agent": "profile-readme"})
    page = urllib.request.urlopen(request, timeout=30).read().decode()
    cells = {}
    for tag in re.findall(r"<td[^>]*data-date[^>]*>", page):
        cells[re.search(r'\bid="([^"]+)"', tag)[1]] = date.fromisoformat(re.search(r'data-date="([^"]+)"', tag)[1])
    tips = dict(re.findall(r'<tool-tip[^>]*\bfor="([^"]+)"[^>]*>\s*(.*?)\s*</tool-tip>', page, re.S))
    if len(cells) < 360 or set(cells) - set(tips):
        raise ValueError("the calendar page has changed")
    count = lambda tip: 0 if tip.startswith("No ") else int(re.match(r"[\d,]+", tip)[0].replace(",", ""))
    return sorted((day, count(tips[key])) for key, day in cells.items())


def intensity(N):
    """Quasi-maximum likelihood over a grid. Returns the fitted path and (w, a, b)."""
    a, b, w = np.meshgrid(np.linspace(.02, .96, 48), np.linspace(0, .96, 49), np.geomspace(.01, 3, 24), indexing="ij")
    keep = a + b < .985
    a, b, w = a[keep], b[keep], w[keep]
    lam, score = np.full(a.shape, max(N[0], .1)), 0
    for now, before in zip(N[1:], N[:-1]):
        lam = w + a * before + b * lam
        score = score + now * np.log(lam) - lam
    k = score.argmax()
    path = [max(N[0], .1)]
    for before in N[:-1]:
        path.append(w[k] + a[k] * before + b[k] * path[-1])
    return np.array(path), (w[k], a[k], b[k])


def draw(days):
    N = np.array([n for _, n in days], float)
    lam, (w, a, b) = intensity(N)
    top = max(N.max(), lam.max(), 1)
    up = lambda n: TALL * np.sqrt(n / top)
    shift = (days[0][0].weekday() + 1) % 7                    # weeks start on Sunday
    place = [divmod(i + shift, 7) for i in range(len(days))]
    ground = lambda week, day: CORNER + week * WEEK + day * DAY

    css, defs, tiles, columns, names = "", "", "", "", ""
    css += (f"@keyframes grow{{0%{{transform:scaleY(0)}}1.6%{{transform:scaleY(1.13)}}2.6%{{transform:scaleY(.95)}}3.6%,84%{{transform:scaleY(1)}}87%,100%{{transform:scaleY(0)}}}}\n"
            f".u{{transform-box:fill-box;transform-origin:bottom;animation:grow {CYCLE}s ease-in-out infinite backwards}}\n")
    for (day, n), (week, d) in zip(days, place):
        p = ground(week, d)
        r, f = WEEK * .74, DAY * .74
        tiles += line([p, p + r, p + r + f, p + f], True)
        if n:
            h, c = np.array([0, -max(3, up(n))]), heat(min(.93, .12 + .8 * np.sqrt(n / top)))
            columns += (f'<g class="u" style="animation-delay:{week * SWEEP:.2f}s">'
                        f'<path d="{line([p + r, p + r + f, p + r + f + h, p + r + h], True)}" fill="{mix(c, NIGHT, .62)}"/>'
                        f'<path d="{line([p + f, p + r + f, p + r + f + h, p + f + h], True)}" fill="url(#c{min(9, int(10 * np.sqrt(n / top)))})"/>'
                        f'<path d="{line([p + h, p + r + h, p + r + f + h, p + f + h], True)}" fill="{mix(c, WHITE, .3)}"/></g>\n')
        if day.day == 1 and week < 52:
            x, y = ground(week, 7.6)
            names += f'<text x="{x:.0f}" y="{y + 12:.0f}" font-size="13" style="fill:{MUTED}">{day:%b}</text>'
    for k in range(10):
        c = heat(min(.93, .12 + .08 * (k + .5)))
        defs += gradient(f"c{k}", [(0, c), (1, mix(c, NIGHT, .72))], x1=0, x2=0, y1=0, y2=1)

    # The intensity runs along the wall behind the columns, in step with the days that rise.
    wall = [ground((i + shift) / 7, -1.2) for i in range(len(days))]
    curve = [p - (0, up(v)) for p, v in zip(wall, lam)]
    length = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(curve, axis=0), axis=1))])
    share = 100 * SWEEP * place[-1][0] / CYCLE                # the sweep, in % of the loop
    knots = range(0, len(days), 7)
    draws = "".join(f"{share * i / (len(days) - 1):.2f}%{{stroke-dashoffset:{1 - length[i] / length[-1]:.4f}}}" for i in knots)
    moves = "".join(f"{share * i / (len(days) - 1):.2f}%{{stroke-dashoffset:{-length[i] / length[-1]:.4f}}}" for i in knots)
    css += f"@keyframes trace{{{draws}{share:.2f}%,100%{{stroke-dashoffset:0}}}}.t{{stroke-dasharray:1;animation:trace {CYCLE}s linear infinite}}\n"
    css += f"@keyframes run{{{moves}{share:.2f}%,100%{{stroke-dashoffset:-1}}}}.r{{stroke-dasharray:0 2;stroke-dashoffset:-1;animation:run {CYCLE}s linear infinite}}\n"
    css += f"@keyframes area{{0%,{share * .5:.1f}%{{opacity:0}}{share + 4:.1f}%,86%{{opacity:1}}97%,100%{{opacity:0}}}}.a{{animation:area {CYCLE}s linear infinite}}\n"
    css += f"@keyframes keep{{0%,92%{{opacity:1}}98%,99.9%{{opacity:0}}100%{{opacity:1}}}}.k{{animation:keep {CYCLE}s linear infinite}}\n"
    css += "@keyframes breathe{50%{opacity:.6}}.b{animation:breathe 9s ease-in-out infinite}\n"
    low, high = min(p[1] for p in curve), wall[-1][1]
    defs += gradient("ink", [(0, WHITE), (.35, AMBER), (.7, ROSE), (1, VIOLET)], gradientUnits="userSpaceOnUse", x1=0, x2=0, y1=f"{low:.0f}", y2=f"{high:.0f}")
    defs += gradient("under", [(0, ROSE, .34), (1, VIOLET, .03)], x1=0, x2=0, y1=0, y2=1)
    defs += gradient("sky", [(0, "#04060f"), (.5, "#0d1036"), (.72, "#25174f"), (1, "#070a1c")], x1=0, x2=0, y1=0, y2=1)
    peak = curve[int(lam.argmax())]
    defs += gradient("sun", [(0, AMBER, .5), (.4, ROSE, .22), (1, ROSE, 0)], "radial")
    path = line(curve)
    trail = "".join(f'<path class="t" pathLength="1" d="{path}" stroke="{c}" stroke-width="{s}" stroke-opacity="{o}"/>'
                    for c, s, o in ((ROSE, 11, .16), ("url(#ink)", 2.6, 1)))
    best = days[int(N.argmax())]
    sub = lambda s: f'<tspan font-size=".7em" dy=".3em">{s}</tspan><tspan dy="-.21em" font-size="1em">\u200b</tspan>'
    i = lambda s: f'<tspan class="i">{s}</tspan>'
    lt, note = i("λ") + sub(i("t")), f"{int((N > 0).sum())} active days, the busiest {best[0].day} {best[0]:%B} with {best[1]}"
    body = f'''<rect width="{W}" height="{H}" fill="url(#sky)"/>
<circle class="b" cx="{peak[0]:.0f}" cy="{peak[1] + 40:.0f}" r="230" fill="url(#sun)"/>
<path d="{tiles}" fill="{VIOLET}" fill-opacity=".13"/>
<path class="a" d="{line(curve + wall[::-1], True)}" fill="url(#under)"/>
<g class="k" fill="none" stroke-linecap="round" stroke-linejoin="round">{trail}<path class="r" pathLength="1" d="{path}" stroke="{WHITE}" stroke-width="9"/></g>
{columns}{names}
<text x="40" y="58" font-size="29" font-weight="600">{int(N.sum()):,} contributions in a year</text>
<text x="40" y="84" font-size="15" style="fill:{MUTED}">{note}</text>
<text x="40" y="{H - 20}" font-size="16">{lt} = {w:.2f} + {a:.2f} {i("N")}{sub(i("t") + "−1")} + {b:.2f} {i("λ")}{sub(i("t") + "−1")}</text>
<text x="{W - 40}" y="{H - 20}" text-anchor="end" font-size="14.5" style="fill:{MUTED}">each column is a day, the curve is the fitted intensity</text>'''
    return svg(W, H, f"{int(N.sum()):,} contributions in the past year", css, body, defs)


def repositories(first, last):
    """Commits per public repository between two dates. Private ones are left out."""
    query = '''query($u:String!,$a:DateTime!,$b:DateTime!){user(login:$u){contributionsCollection(from:$a,to:$b){
      commitContributionsByRepository(maxRepositories:50){repository{nameWithOwner isPrivate} contributions{totalCount}}}}}'''
    data = json.dumps({"query": query, "variables": {"u": USER, "a": f"{first}T00:00:00Z", "b": f"{last}T23:59:59Z"}}).encode()
    token = os.environ.get("GITHUB_TOKEN") or subprocess.run(["gh", "auth", "token"], capture_output=True, text=True).stdout.strip()
    request = urllib.request.Request("https://api.github.com/graphql", data, {"Authorization": f"bearer {token}", "User-Agent": "profile-readme"})
    answer = json.loads(urllib.request.urlopen(request, timeout=30).read())
    found = answer["data"]["user"]["contributionsCollection"]["commitContributionsByRepository"]
    return sorted(((r["contributions"]["totalCount"], r["repository"]["nameWithOwner"]) for r in found
                   if not r["repository"]["isPrivate"]), reverse=True)


def months(days, show=6):
    """One section per month that opens on a click, the latest first."""
    groups = defaultdict(list)
    for day, n in days:
        groups[day.year, day.month].append((day, n))
    out = []
    for (year, month), rows in sorted(groups.items(), reverse=True):
        total = sum(n for _, n in rows)
        if not total or len(out) == show:
            continue
        first, last = date(year, month, 1), date(year, month, calendar.monthrange(year, month)[1])
        active = sum(n > 0 for _, n in rows)
        plural = lambda n, word: f"{n:,} {word}{'' if n == 1 else 's'}"
        text = f"<details{'' if out else ' open'}>\n<summary><b>{first:%B %Y}</b> · {plural(total, 'contribution')} on {plural(active, 'day')}</summary>\n\n"
        for n, name in repositories(first, last)[:5]:
            url = f"https://github.com/{name}/commits?author={USER}&since={first}&until={last}"
            text += f"- [{html.escape(name.split('/')[1] if name.startswith(USER + '/') else name)}]({url}): {plural(n, 'commit')}\n"
        text += f"- [Everything in {first:%B}](https://github.com/{USER}?tab=overview&from={first}&to={last})\n\n</details>\n"
        out.append(text)
    return "\n".join(out)


if __name__ == "__main__":
    days = calendar_days()
    drawing, sections = draw(days), months(days)
    readme = ROOT / "README.md"
    text, found = re.subn(r"(<!-- activity -->\n).*?(<!-- /activity -->)", lambda m: m[1] + sections + m[2],
                          readme.read_text(encoding="utf-8"), flags=re.S)
    if found != 1:
        raise SystemExit("README.md needs one pair of activity markers")
    (ROOT / "assets" / "activity.svg").write_text(drawing, encoding="utf-8")
    readme.write_text(text, encoding="utf-8")
