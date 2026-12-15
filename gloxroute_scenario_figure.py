"""GloXRoute research-scenario figure (same style and palette as Figure 1).

One user task that needs a scarce capability crosses agents of three vendors that speak
different protocols. Numbered callouts mark the four challenges named in the introduction:
(1) capability scarcity, (2) protocol heterogeneity, (3) load and failures,
(4) self-reported state and accountability.

Run:   python gloxroute_scenario_figure.py
Needs: matplotlib (Python 3.9+)
Out:   figs/fig_scenario.png / .pdf / .svg
"""
from pathlib import Path
import math
import matplotlib
matplotlib.use('Agg')
matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['ps.fonttype'] = 42
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch, Wedge
from matplotlib.lines import Line2D

FIG_DIR = Path("./figs")
FIG_DIR.mkdir(parents=True, exist_ok=True)
BASE = FIG_DIR / "fig24_scenario"

P = {
    'ink': '#202D37', 'muted': '#54616D', 'outline': '#344455',
    'blue': '#215C98', 'blue_light': '#EBF3FA', 'blue_header': '#D4E5F4', 'blue_edge': '#2473B1',
    'violet': '#644F88', 'violet_light': '#F1EDF8', 'violet_header': '#E3DBF0', 'violet_edge': '#72538D',
    'green': '#377D4A', 'green_light': '#EDF6EB', 'green_header': '#DDEED8', 'green_edge': '#5B8E46',
    'sand': '#F7EFDF', 'sand_header': '#F1E2C7', 'sand_edge': '#8A6D3B',
    'red': '#B03A2E', 'red_light': '#FBE9E7', 'grey': '#9AA3AB', 'grey_light': '#EEF0F2',
    'white': '#FFFFFF', 'line': '#A7B1BA', 'faint': '#F7F9FB', 'gold': '#C9932B',
}
SANS, SERIF = 'DejaVu Sans', 'DejaVu Serif'

fig, ax = plt.subplots(figsize=(12, 6.0), dpi=200)
ax.set_xlim(0, 100)
ax.set_ylim(0, 50)
ax.axis('off')
fig.patch.set_facecolor('white')


def box(x, y, w, h, fill='white', edge='outline', r=.7, lw=1.0, z=1, ls='-'):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f'round,pad=0.02,rounding_size={r}',
                                linewidth=lw, facecolor=P.get(fill, fill), linestyle=ls,
                                edgecolor=P.get(edge, edge), zorder=z))


def label(x, y, text, size=9, weight='normal', color='ink', ha='left', va='center',
          family=SANS, style='normal', z=12, linespacing=1.15):
    ax.text(x, y, text, fontsize=size, fontweight=weight, color=P.get(color, color), ha=ha, va=va,
            fontfamily=family, fontstyle=style, linespacing=linespacing, zorder=z)


def arrow(a, b, color='outline', lw=1.3, mutation=10, z=7, ls='-', style='-|>', rad=0.0):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=mutation, linewidth=lw,
                                 color=P.get(color, color), zorder=z, shrinkA=0, shrinkB=0,
                                 linestyle=ls, connectionstyle=f'arc3,rad={rad}'))


def line(a, b, color='line', lw=1.0, z=3, ls='-'):
    ax.add_line(Line2D([a[0], b[0]], [a[1], b[1]], color=P.get(color, color), lw=lw, zorder=z,
                       linestyle=ls))


def callout(x, y, n):
    ax.add_patch(Circle((x, y), 1.05, facecolor=P['gold'], edgecolor='white', lw=1.0, zorder=14))
    label(x, y, str(n), 8.5, 'bold', 'white', ha='center', z=15)


R = 2.35
EDGE = {'A2A': 'blue_edge', 'MCP': 'violet_edge', 'REST': 'green_edge'}
FILL = {'A2A': '#D7E8F8', 'MCP': '#ECE4F5', 'REST': '#E0F2DD'}


def agent(x, y, cap, proto, state='ok'):
    fill, edge = FILL[proto], P[EDGE[proto]]
    if state == 'failed':
        fill, edge = P['grey_light'], P['grey']
    ax.add_patch(Circle((x, y), R, facecolor=fill, edgecolor=edge,
                        linewidth=2.0 if state in ('busy', 'provider') else 1.2,
                        linestyle='--' if state == 'failed' else '-', zorder=8))
    if state == 'busy':
        ax.add_patch(Circle((x, y), R + .45, facecolor='none', edgecolor=P['red'], lw=1.6, zorder=8))
    if state == 'provider':
        ax.add_patch(Circle((x, y), R + .45, facecolor='none', edgecolor=P['gold'], lw=2.0, zorder=8))
    label(x, y, cap, 8.3 if len(cap) <= 6 else 7.3, 'bold', 'muted' if state == 'failed' else 'ink', ha='center', z=10)
    if state == 'failed':
        label(x + 1.7, y + 1.7, '✕', 11, 'bold', 'red', ha='center', z=11)


def load_bar(x, y, frac, w=4.2, colour='red', text=None):
    box(x, y, w, .75, 'white', 'outline', .15, .5, z=10)
    ax.add_patch(FancyBboxPatch((x, y), w * frac, .75, boxstyle='round,pad=0,rounding_size=.15',
                                facecolor=P[colour], edgecolor='none', zorder=11))
    if text:
        label(x + w + .5, y + .38, text, 7.8, color=colour)


# ---------------------------------------------------------------- user and task
ax.add_patch(Circle((5.2, 31.5), 1.6, facecolor=P['blue_header'], edgecolor=P['outline'], lw=1, zorder=5))
ax.add_patch(Wedge((5.2, 26.6), 3.0, 0, 180, facecolor=P['blue_header'], edgecolor=P['outline'], lw=1, zorder=5))
label(5.2, 24.4, 'User', 9.5, 'bold', ha='center')
box(0.8, 12.4, 10.0, 10.0, 'sand', 'sand_edge', .5, .8)
label(1.6, 20.9, 'Task t', 9.5, 'bold')
label(1.6, 18.5, 'needs: math', 8.5)
label(1.6, 16.5, 'reasoning', 8.5)
label(1.6, 14.2, 'deadline 12 ms', 8.5, 'bold', 'red')

# ---------------------------------------------------------------- vendor domains
domains = [(13.5, 'Vendor A agents', 'A2A', 'blue_light', 'blue_edge'),
           (39.5, 'Vendor B agents', 'MCP', 'violet_light', 'violet_edge'),
           (65.5, 'Vendor C agents', 'REST', 'green_light', 'green_edge')]
for x0, name, proto, fill, edge in domains:
    box(x0, 3.0, 24.0, 31.0, fill, edge, 1.0, 1.1, z=1)
    label(x0 + 1.2, 32.0, name, 9.5, 'bold')
    label(x0 + 22.8, 32.0, proto, 9, 'bold', EDGE[proto].replace('_edge', ''), ha='right')

N = {'o': (19.5, 18.0, 'orches-\ntrator', 'A2A', 'ok'),
     'a1': (31.0, 25.5, 'search', 'A2A', 'ok'),
     'a2': (31.5, 10.5, 'plan', 'A2A', 'ok'),
     'b1': (45.5, 25.0, 'code', 'MCP', 'busy'),
     'b2': (51.0, 11.0, 'summary', 'MCP', 'ok'),
     'b3': (57.5, 24.0, 'translate', 'MCP', 'ok'),
     'c1': (71.5, 24.5, 'plan', 'REST', 'failed'),
     'c2': (79.5, 11.0, 'math', 'REST', 'provider'),
     'c3': (83.0, 25.5, 'search', 'REST', 'ok')}
links = [('o', 'a1'), ('o', 'a2'), ('a1', 'a2'), ('a1', 'b1'), ('a2', 'b1'), ('a2', 'b2'), ('b1', 'b3'),
         ('b2', 'b3'), ('b1', 'b2'), ('b3', 'c1'), ('c1', 'c3'), ('c1', 'c2'), ('c3', 'c2')]
for a, b in links:
    line(N[a][:2], N[b][:2], 'line', 1.0, z=2)
route = [('o', 'a2'), ('a2', 'b2'), ('b2', 'c2')]
for a, b in route:
    (x1, y1), (x2, y2) = N[a][:2], N[b][:2]
    L = math.hypot(x2 - x1, y2 - y1); ux, uy = (x2 - x1) / L, (y2 - y1) / L
    arrow((x1 + (R + .2) * ux, y1 + (R + .2) * uy), (x2 - (R + .6) * ux, y2 - (R + .6) * uy), 'blue', 2.6, 14, z=6)
for k, (x, y, cap, proto, st) in N.items():
    agent(x, y, cap, proto, st)
arrow((10.9, 17.4), (19.5 - R - .3, 17.9), 'sand_edge', 1.4, 11)

# protocol-boundary badges on the route
for a, b in [('a2', 'b2'), ('b2', 'c2')]:
    (x1, y1), (x2, y2) = N[a][:2], N[b][:2]
    mx, my = (x1 + x2) / 2, (y1 + y2) / 2
    ax.add_patch(Circle((mx, my), 1.1, facecolor='white', edgecolor=P['outline'], lw=.9, zorder=9))
    label(mx, my, '⇄', 9, 'bold', ha='center', z=10)

# load bars and states
load_bar(43.4, 20.7, .95, text='95 %')
label(45.5, 29.0, 'overloaded', 8, 'bold', 'red', ha='center')
label(71.5, 28.6, 'failed', 8, 'bold', 'red', ha='center')
box(45.5, 4.3, 15.5, 3.4, 'white', 'red', .4, .9, z=9)
label(46.2, 6.6, 'claims load 5 %', 8.2, 'bold', 'red')
label(46.2, 5.0, 'true load 40 %', 8.2, color='muted')
line((50.0, 7.7), (50.6, 8.7), 'red', .9, z=9)
label(79.5, 6.6, '13 of 200 agents\nprovide "math"', 8, ha='center', linespacing=1.05)

# ---------------------------------------------------------------- coordinator
box(34.0, 39.6, 34.0, 8.6, 'violet_light', 'violet', .8, 1.2, z=3)
label(51.0, 46.0, 'Coordinator on a gateway agent', 10, 'bold', ha='center', family=SERIF)
label(51.0, 43.2, 'distance from every agent to the nearest provider', 8.5, ha='center')
label(51.0, 41.3, 'of each capability, rebuilt when agents report changes', 8.5, ha='center')
for xd in (25.5, 51.5, 77.5):
    arrow((xd - 1.2, 34.2), (xd - 1.2, 39.4), 'violet', 1.0, 8, ls='--')
    arrow((xd + 1.2, 39.4), (xd + 1.2, 34.2), 'violet', 1.0, 8, ls='--')
label(27.6, 36.8, 'reports ↑   guidance ↓', 7.8, color='violet')

# ---------------------------------------------------------------- operator / auditor
box(90.5, 3.0, 9.0, 31.0, 'sand', 'sand_edge', .8, 1.0)
ax.add_patch(Circle((95.0, 28.3), 1.4, facecolor=P['sand_header'], edgecolor=P['outline'], lw=1, zorder=5))
ax.add_patch(Wedge((95.0, 24.2), 2.6, 0, 180, facecolor=P['sand_header'], edgecolor=P['outline'], lw=1, zorder=5))
label(95.0, 21.4, 'Operator', 9, 'bold', ha='center')
label(95.0, 17.4, 'Why was\nthis hop\nchosen?', 8.2, ha='center', style='italic')
label(95.0, 10.4, 'Which\nclaim was\nfalse?', 8.2, ha='center', style='italic')
label(95.0, 5.2, 'reads the\nrecords', 7.8, ha='center', color='muted')
arrow((83.0, 11.0), (90.3, 11.0), 'sand_edge', 1.1, 9, ls='--')

# ---------------------------------------------------------------- challenge callouts
callout(79.5 + R + 1.2, 11.0 + R + .6, 1)      # scarce capability
callout(41.2, 12.3, 2)                         # protocol boundary on the route
callout(45.5 + R + 1.4, 25.0 + R + .4, 3)      # overloaded
callout(71.5 - R - 1.2, 24.5 + R + .6, 3)      # failed
callout(61.9, 6.0, 4)                          # misreporting
callout(97.9, 30.9, 4)                         # accountability

# legend strip
lx, ly = 0.8, 41.0
box(lx, ly - 1.0, 31.5, 8.2, 'faint', 'line', .5, .7)
items = [(1, 'scarce capability'), (2, 'protocol boundary'), (3, 'overload, failure'),
         (4, 'false claims, audit')]
for i, (n, txt) in enumerate(items):
    cx = lx + 1.6 + (i % 2) * 15.3
    cy = ly + 4.8 - (i // 2) * 2.9
    callout(cx, cy, n)
    label(cx + 1.6, cy, txt, 8.3)

fig.subplots_adjust(left=.005, right=.995, bottom=.005, top=.995)
for ext in ('png', 'pdf', 'svg'):
    fig.savefig(BASE.with_suffix('.' + ext), dpi=300, bbox_inches='tight', pad_inches=.05,
                facecolor='white')
plt.close(fig)
print('Created', BASE.with_suffix('.png'), BASE.with_suffix('.pdf'), BASE.with_suffix('.svg'))