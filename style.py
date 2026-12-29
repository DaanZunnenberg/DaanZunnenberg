"""Shared look of the drawings: night blue, dusk violet and rose, city-light amber."""
NIGHT, INDIGO, VIOLET, ROSE, AMBER, ICE, WHITE = (
    "#04060f", "#141c4a", "#7c6cf2", "#ff6b8b", "#ffb65c", "#8fe3ff", "#f6f1ea")
MUTED = "#b4bbd6"
SERIF = "Baskerville,'Libre Baskerville','Iowan Old Style','Palatino Linotype',Palatino,Georgia,serif"


def svg(w, h, title, css, body, defs=""):
    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" aria-labelledby="t">
<title id="t">{title}</title>
<style>
text{{font-family:{SERIF};fill:{WHITE}}}
.i{{font-style:italic}}
{css}
@media (prefers-reduced-motion:reduce){{*{{animation:none!important}}}}
</style>
<defs><clipPath id="card"><rect width="{w}" height="{h}" rx="16"/></clipPath>{defs}</defs>
<g clip-path="url(#card)"><rect width="{w}" height="{h}" fill="{NIGHT}"/>
{body}
</g></svg>
'''


def gradient(name, stops, kind="linear", **where):
    """stops: (offset, colour) or (offset, colour, opacity)."""
    attrs = "".join(f' {k}="{v}"' for k, v in where.items())
    body = "".join(f'<stop offset="{s[0]}" stop-color="{s[1]}"' + (f' stop-opacity="{s[2]}"' if len(s) > 2 else "") + "/>"
                   for s in stops)
    return f'<{kind}Gradient id="{name}"{attrs}>{body}</{kind}Gradient>'


def mix(a, b, t):
    ca, cb = [[int(c[i:i + 2], 16) for i in (1, 3, 5)] for c in (a, b)]
    return "#" + "".join(f"{round(x + (y - x) * t):02x}" for x, y in zip(ca, cb))


def line(points, closed=False):
    return "M" + "L".join(f"{x:.1f},{y:.1f}" for x, y in points) + ("Z" if closed else "")


def appear(name, start, end=94):
    """Keyframes that fade something in at start % and out at the end of the loop."""
    return f"@keyframes {name}{{0%,{start:.1f}%{{opacity:0;visibility:hidden}}{start + 2.5:.1f}%,{end}%{{opacity:1;visibility:visible}}100%{{opacity:0;visibility:hidden}}}}\n"


def trace(name, start, stop, end=94):
    """Keyframes that draw a path (pathLength=1) between start % and stop %."""
    return (f"@keyframes {name}{{0%,{start:.1f}%{{stroke-dashoffset:1;opacity:0;visibility:hidden}}{start + .1:.1f}%{{opacity:1;visibility:visible}}"
            f"{stop:.1f}%,{end}%{{stroke-dashoffset:0;opacity:1;visibility:visible}}100%{{stroke-dashoffset:0;opacity:0;visibility:hidden}}}}\n")
