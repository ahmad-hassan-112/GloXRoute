from pathlib import Path
import math
import matplotlib
matplotlib.use('Agg')
matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['ps.fonttype'] = 42
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch
from matplotlib.lines import Line2D

FIG_DIR = Path("./figs")
FIG_DIR.mkdir(parents=True, exist_ok=True)
BASE = FIG_DIR / "fig1_architecture"

P = {
    'ink': '#202D37', 'muted': '#54616D', 'outline': '#344455',
    'blue': '#215C98', 'blue_light': '#EBF3FA', 'blue_header': '#D4E5F4',
    'violet': '#644F88', 'violet_light': '#F1EDF8', 'violet_header': '#E3DBF0',
    'green': '#377D4A', 'green_light': '#EDF6EB', 'green_header': '#DDEED8',
    'sand': '#F7EFDF', 'sand_header': '#F1E2C7', 'sand_edge': '#8A6D3B',
    'white': '#FFFFFF', 'line': '#A7B1BA', 'faint': '#F7F9FB',
}
SANS, SERIF, MONO = 'DejaVu Sans', 'DejaVu Serif', 'DejaVu Sans Mono'

fig, ax = plt.subplots(figsize=(12, 7.4), dpi=200)
ax.set_xlim(0, 100)
ax.set_ylim(0, 62)
ax.axis('off')
fig.patch.set_facecolor('white')


def box(x, y, w, h, fill='white', edge='outline', r=.7, lw=1.0, z=1):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f'round,pad=0.02,rounding_size={r}',
                                linewidth=lw, facecolor=P.get(fill, fill),
                                edgecolor=P.get(edge, edge), zorder=z))


def label(x, y, text, size=9.5, weight='normal', color='ink', ha='left', va='center',
          family=SANS, style='normal', z=8, linespacing=1.2):
    ax.text(x, y, text, fontsize=size, fontweight=weight, color=P.get(color, color),
            ha=ha, va=va, fontfamily=family, fontstyle=style, linespacing=linespacing, zorder=z)


def arrow(a, b, color='outline', lw=1.4, mutation=11, z=7):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle='-|>', mutation_scale=mutation, linewidth=lw,
                                 color=P.get(color, color), zorder=z, shrinkA=0, shrinkB=0))


def line(a, b, color='line', lw=1.0, z=3):
    ax.add_line(Line2D([a[0], b[0]], [a[1], b[1]], color=P.get(color, color), lw=lw, zorder=z))


def badge(x, y, n, fill, r=1.15, size=9.5):
    ax.add_patch(Circle((x, y), r, facecolor=P[fill], edgecolor='none', zorder=9))
    label(x, y, str(n), size, 'bold', 'white', ha='center', z=10)


def panel(x, y, w, h, n, title, edge, header, sub=None):
    """Panel with a numbered header bar of fixed height."""
    hh = 4.4
    box(x, y, w, h, 'white', edge, .8, 1.25)
    box(x, y + h - hh, w, hh, header, edge, .8, 1.0, z=2)
    badge(x + 2.0, y + h - hh / 2, n, edge if edge in P else 'outline')
    ty = y + h - hh / 2 + (0.75 if sub else 0)
    label(x + 3.9, ty, title, 12, 'bold', family=SERIF)
    if sub:
        label(x + 3.9, y + h - hh / 2 - 1.15, sub, 8.5, color='muted')


def agent(x, y, name, proto):
    f, e = {'A2A': ('#D7E8F8', '#2473B1'), 'MCP': ('#ECE4F5', '#72538D'),
            'REST': ('#E0F2DD', '#5B8E46')}[proto]
    ax.add_patch(Circle((x, y), 2.55, facecolor=f, edgecolor=e, linewidth=1.2, zorder=7))
    label(x, y + .75, name, 12, 'bold', ha='center')
    box(x - 1.75, y - 1.55, 3.5, 1.45, 'white', e, .25, .7, z=9)
    label(x, y - 0.83, proto, 7.5, 'bold', ha='center', z=10)


TOP, BOT = 60.0, 1.0

# ---------------------------------------------------------------- 1  network
NX, NW = 0.8, 23.0
panel(NX, BOT, NW, TOP - BOT, 1, 'IoA network', 'outline', 'blue_header',
      sub='heterogeneous agents and protocols')
nodes = {'s': (6.4, 49.0), 'a': (17.4, 47.3), 'b': (4.9, 39.8), 'c': (17.8, 38.4),
         'e': (6.9, 30.6), 'd': (18.4, 29.6), 't': (15.6, 21.6)}
protocols = {'s': 'A2A', 'a': 'MCP', 'b': 'REST', 'c': 'A2A', 'd': 'REST', 'e': 'MCP', 't': 'MCP'}
for a, b in [('s', 'b'), ('s', 'a'), ('b', 'a'), ('b', 'c'), ('b', 'e'), ('a', 'c'),
             ('e', 'c'), ('e', 'd'), ('c', 'd'), ('d', 't')]:
    line(nodes[a], nodes[b], 'line', 1.1, z=2)
for a, b in [('s', 'a'), ('a', 'c'), ('c', 'd'), ('d', 't')]:
    (x1, y1), (x2, y2) = nodes[a], nodes[b]
    L = math.hypot(x2 - x1, y2 - y1); ux, uy = (x2 - x1) / L, (y2 - y1) / L
    arrow((x1 + 2.65 * ux, y1 + 2.65 * uy), (x2 - 2.75 * ux, y2 - 2.75 * uy), 'blue', 2.8, 15, z=5)
for n, (x, y) in nodes.items():
    agent(x, y, n, protocols[n])
label(9.6, 53.0, 'source', 8.5, 'bold', color='muted')
arrow((9.4, 52.6), (8.0, 51.4), 'muted', .9, 8)
box(1.8, 17.0, 11.0, 3.4, 'sand', 'sand_edge', .4, .7)
label(7.3, 18.7, 't provides the\nrequired capability c$_t$', 8.5, ha='center', linespacing=1.1)
arrow((12.8, 19.4), (13.2, 20.0), 'muted', .8, 7)

box(1.8, 2.0, 21.6, 13.4, 'faint', 'line', .5, .7)
label(2.8, 14.0, 'Agents (protocol)', 9.5, 'bold')
for j, (k, desc, fill) in enumerate([('A2A', 'Agent-to-Agent', 'blue_light'),
                                     ('MCP', 'Model Context Protocol', 'violet_light'),
                                     ('REST', 'RESTful API', 'green_light')]):
    y = 11.7 - 2.0 * j
    box(2.8, y - .65, 4.0, 1.35, fill, 'line', .25, .5)
    label(4.8, y, k, 8.5, 'bold', ha='center')
    label(7.5, y, desc, 9)
arrow((2.9, 5.6), (6.7, 5.6), 'blue', 2.4, 12)
label(7.5, 5.6, 'Selected route', 9)
line((2.9, 3.6), (6.7, 3.6), 'line', 1.5)
label(7.5, 3.6, 'Other link', 9)

# ---------------------------------------------------------------- 2  coordinator
CX, CW, CY = 29.0, 42.4, 35.2
panel(CX, CY, CW, TOP - CY, 2, 'Global coordinator', 'violet', 'violet_header',
      sub='on the gateway agent')
steps = [(51.8, 'Collect event-triggered reports', 'load moved by more than η, or failure / recovery'),
         (46.9, 'Compute capability distances', 'd(v, c): cost to the nearest provider of c'),
         (42.0, 'Publish guidance', 'distances d(n, c) and recommended next hop n̂(u, c)')]
for i, (cy, title, sub) in enumerate(steps, 1):
    box(CX + 1.0, cy - 2.1, CW - 2.0, 4.3, 'violet_light', 'violet_header', .5, .5)
    badge(CX + 3.0, cy, i, 'violet', r=1.0, size=8.5)
    label(CX + 5.0, cy + .85, title, 10, 'bold')
    label(CX + 5.0, cy - .95, sub, 8.8)
label(CX + 1.4, 37.4, 'Rebuild when the reported change reaches θ, or at once on failure / recovery.',
      8.3, style='italic', color='muted')

# ---------------------------------------------------------------- 3  local router
RX, RW, RTOP = 29.0, 42.4, 31.6
panel(RX, BOT, RW, RTOP - BOT, 3, 'Local glass-box router', 'green', 'green_header',
      sub='runs at every agent, for every hop')
flow = [(23.3, 'Deadline-budget filter', 'keep n with  Σ$_t$ + T(n) ≤ B$_t$'),
        (16.1, 'Cost first', 'keep n within 1 % of  min T(n),\nT(n) = w(u, n) + d(n, c$_t$)'),
        (8.9, 'Break near-ties', 'forward to the highest score\nσ(n) = wᵀx(n)')]
FX, FW = RX + 1.0, 23.4
for i, (yc, title, desc) in enumerate(flow, 1):
    box(FX, yc - 3.0, FW, 6.0, 'green_light', '#BCD7BA', .45, .7)
    badge(FX + 2.0, yc + 1.6, i, 'green', r=1.0, size=8.5)
    label(FX + 4.0, yc + 1.6, title, 10, 'bold')
    label(FX + 1.3, yc - 1.1, desc, 8.8, linespacing=1.15)
for y0 in (20.2, 13.0):
    arrow((FX + FW / 2, y0), (FX + FW / 2, y0 - .95), 'outline', 1.1, 9)
SX, SW = FX + FW + 1.0, RX + RW - (FX + FW + 1.0) - 1.0
box(SX, 5.9, SW, 20.4, 'white', 'green', .5, .8)
box(SX, 23.6, SW, 2.7, 'green_header', 'green', .5, .7, z=2)
label(SX + SW / 2, 24.95, 'Score features x(n)', 9.5, 'bold', ha='center')
for i, f in enumerate(['capability match', 'recommended next hop', 'guidance hint', 'reliability',
                       'protocol match', 'resource', 'load', 'dead end', 'cost advantage']):
    label(SX + 1.0, 22.2 - i * 1.78, '•  ' + f, 8.8)
label(RX + RW / 2, 3.2, '✓ exact per-hop explanation     ✓ every claim used is recorded',
      9, 'bold', color='green', ha='center')

# ---------------------------------------------------------------- 4  record
DX, DW = 76.4, 22.8
panel(DX, BOT, DW, TOP - BOT, 4, 'Decision record', 'sand_edge', 'sand_header',
      sub='one line per hop, for audit')
box(DX + 1.0, 18.6, DW - 2.0, 35.8, 'faint', 'outline', .5, .6)
label(DX + 2.0, 52.6, 'hop c → d (example)', 8.8, 'bold', color='muted')
trace = ['from=c -> to=d', 'cap_match=0.000', 'rec_match=1.000', 'hint=0.412',
         'reliability=0.887', 'proto_match=0.000', 'resource=0.640', 'load=0.231',
         'dead_end=0.000', 'cost_advantage=0.000', 'tie_score=4.128', 'feasible=2/3',
         'cost_tied=2', 'budget_left=3.210']
for i, s in enumerate(trace):
    label(DX + 2.0, 50.2 - i * 2.28, s, 8.6, family=MONO)
box(DX + 1.0, 2.0, DW - 2.0, 15.4, 'sand', 'sand_edge', .5, .6)
label(DX + 2.0, 15.6, 'Auditor checks each claim', 9.5, 'bold')
for i, (claim, obs) in enumerate([('load', 'hop delay'), ('protocol', 'translation log'),
                                  ('reliability', 'retries')]):
    y = 12.6 - 2.6 * i
    label(DX + 2.0, y, claim, 9, 'bold')
    label(DX + 9.6, y, '→  ' + obs, 9)
label(DX + 2.0, 3.6, 'All values are illustrative.', 8, style='italic', color='muted')

# ---------------------------------------------------------------- links between panels
arrow((NX + NW + .1, 50.0), (CX - .1, 50.0), 'outline', 1.5, 12)
label((NX + NW + CX) / 2, 53.0, 'state\nreports', 8, 'bold', ha='center', linespacing=1.05)
arrow((CX + CW / 2, CY - .1), (CX + CW / 2, RTOP + .1), 'outline', 1.5, 12)
label(CX + CW / 2 + 1.0, (CY + RTOP) / 2, 'guidance', 8.5, 'bold')
arrow((RX - .1, 16.1), (NX + NW + .1, 16.1), 'outline', 1.5, 12)
label((NX + NW + RX) / 2, 19.0, 'next\nhop', 8, 'bold', ha='center', linespacing=1.05)
arrow((RX + RW + .1, 30.0), (DX - .1, 30.0), 'outline', 1.5, 12)
label((RX + RW + DX) / 2, 33.0, 'record', 8, 'bold', ha='center')

fig.subplots_adjust(left=.005, right=.995, bottom=.005, top=.995)
for ext in ('png', 'pdf', 'svg'):
    fig.savefig(BASE.with_suffix('.' + ext), dpi=300, bbox_inches='tight', pad_inches=.05,
                facecolor='white')
plt.close(fig)
print('Created', BASE.with_suffix('.png'), BASE.with_suffix('.pdf'), BASE.with_suffix('.svg'))