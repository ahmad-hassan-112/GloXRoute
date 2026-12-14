"""Rebuild the NEW GloXRoute Figure 1 concept as an editable Matplotlib diagram.

This is a vector recreation, not the code that produced the AI-generated reference.
It is independent of the manuscript PDFs.  All illustration values are examples.

Run:
    python gloxroute_figure1_new_design.py

Dependencies: matplotlib (Python 3.9+)
Outputs alongside this file: gloxroute_figure1_new_design.png, .pdf and .svg
"""
from pathlib import Path
import math
import matplotlib
matplotlib.use('Agg')
matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['ps.fonttype'] = 42
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch, Rectangle
from matplotlib.lines import Line2D

FIG_DIR = Path("./figs")
FIG_DIR.mkdir(parents=True, exist_ok=True)

BASE = FIG_DIR / "fig1_architecture"

P = {
    'ink': '#202D37', 'muted': '#54616D', 'outline': '#344455',
    'blue': '#215C98', 'blue_light': '#EBF3FA', 'blue_header': '#D4E5F4',
    'violet': '#644F88', 'violet_light': '#F1EDF8', 'violet_header': '#E3DBF0',
    'green': '#377D4A', 'green_light': '#EDF6EB', 'green_header': '#DDEED8',
    'sand': '#F7EFDF', 'sand_header': '#F1E2C7',
    'white': '#FFFFFF', 'line': '#A7B1BA', 'faint': '#F7F9FB',
}

fig, ax = plt.subplots(figsize=(16.5, 11.7), dpi=190)
ax.set_xlim(0, 100)
ax.set_ylim(0, 71)
ax.axis('off')
fig.patch.set_facecolor('white')

# Primitives use absolute diagram coordinates; changing text or modules is simple.
def box(x, y, w, h, fill='white', edge='outline', r=.8, lw=1.25, z=1):
    patch = FancyBboxPatch((x, y), w, h,
                           boxstyle=f'round,pad=0.02,rounding_size={r}',
                           linewidth=lw, facecolor=P.get(fill, fill),
                           edgecolor=P.get(edge, edge), zorder=z)
    ax.add_patch(patch)
    return patch

def bar(x, y, w, h, fill, z=2):
    ax.add_patch(Rectangle((x,y),w,h,linewidth=0,facecolor=P.get(fill, fill),zorder=z))

def label(x, y, text, size=10, weight='normal', color='ink', ha='left', va='center',
          family='DejaVu Sans', style='normal', z=8, linespacing=1.25):
    return ax.text(x, y, text, fontsize=size, fontweight=weight,
                   color=P.get(color,color), ha=ha, va=va,
                   fontfamily=family, fontstyle=style,
                   linespacing=linespacing, zorder=z)

def arrow(a, b, color='outline', lw=1.6, mutation=12, z=7):
    p = FancyArrowPatch(a, b, arrowstyle='-|>', mutation_scale=mutation,
                        linewidth=lw, color=P.get(color,color), zorder=z,
                        shrinkA=0, shrinkB=0)
    ax.add_patch(p)
    return p

def line(a, b, color='line', lw=1.2, z=3):
    ax.add_line(Line2D([a[0],b[0]],[a[1],b[1]],color=P.get(color,color),lw=lw,zorder=z))

def number(x,y,n,fill):
    ax.add_patch(Circle((x,y),1.25,facecolor=P[fill],edgecolor='none',zorder=5))
    label(x,y,str(n),11,'bold','white',ha='center')

def agent(x,y,name,proto):
    fills={'A2A':('#D7E8F8','#2473B1'), 'MCP':('#ECE4F5','#72538D'),
           'REST':('#E0F2DD','#5B8E46')}
    f,e=fills[proto]
    ax.add_patch(Circle((x,y),2.8,facecolor=f,edgecolor=e,linewidth=1.35,zorder=7))
    label(x,y+.75,name,14,'bold',ha='center')
    box(x-1.65,y-1.45,3.30,1.4,fill='white',edge=e,r=.25,lw=.8,z=9)
    label(x,y-0.75,proto,7.7,'bold',ha='center',z=10)

# Header
label(47,68.9,'GloXRoute architecture',25,'bold',ha='center',family='DejaVu Serif')
line((2,66.8),(98,66.8),color='outline',lw=.85)
label(98,69.0,'Illustrative only; numbers are not experimental data.',
      9.0,color='muted',ha='right',style='italic')

# 1 - Network (left)
box(1.0,3.0,25.4,61.1,'white','outline',.85)
box(1.0,60.5,25.4,3.6,'blue_header','outline',.80,lw=1.0)
label(13.7,62.3,'Heterogeneous IoA network',15,'bold',ha='center',family='DejaVu Serif')

nodes = {'s':(7,54.0),'a':(17.5,52.3),'b':(5.2,44.5),'c':(18.6,43.0),
         'e':(7.4,34.4),'d':(19.4,33.5),'t':(16.8,25.4)}
protocols = {'s':'A2A','a':'MCP','b':'REST','c':'A2A','d':'REST','e':'MCP','t':'MCP'}
links=[('s','b'),('s','a'),('b','a'),('b','c'),('b','e'),('a','c'),
       ('e','c'),('e','d'),('c','d'),('d','t')]
for a,b in links:
    line(nodes[a],nodes[b],'line',1.25,z=2)
selected=[('s','a'),('a','c'),('c','d'),('d','t')]
for a,b in selected:
    x1,y1=nodes[a]; x2,y2=nodes[b]
    dx=x2-x1;dy=y2-y1; length=math.hypot(dx,dy)
    ux,uy=dx/length,dy/length
    arrow((x1+2.9*ux,y1+2.9*uy),(x2-3.0*ux,y2-3.0*uy),color='blue',lw=3.35,mutation=18,z=5)
for n,(x,y) in nodes.items():
    agent(x,y,n,protocols[n])
box(10,57.25,6.6,2.25,'sand','outline',.45,lw=.8)
label(13.3,58.4,'source',9,'bold',ha='center')
arrow((10.8,57.5),(8.65,56.1),'outline',lw=1.1,mutation=9)
box(2.9,23.0,10,4.1,'sand','outline',.45,lw=.8)
label(7.9,25.05,'t provides the required\ncapability cₜ',9.3,ha='center',linespacing=1.15)
arrow((12.9,25.1),(13.8,25.35),'outline',lw=1.0,mutation=9)

# Legend
box(2.2,9.5,23.0,11.9,'faint','line',.65,lw=.8)
label(3.3,19.95,'Agents (protocol)',10.8,'bold')
leg=[('A2A','Agent-to-Agent'),('MCP','Model Context Protocol'),('REST','RESTful API')]
for j,(k,desc) in enumerate(leg):
    y=17.55-1.95*j
    fill={'A2A':'blue_light','MCP':'violet_light','REST':'green_light'}[k]
    box(3.3,y-.57,4.1,1.23,fill,'line',.25,lw=.6)
    label(5.35,y,k,9,'bold',ha='center')
    label(8.4,y,desc,9.4)
arrow((3.4,11.95),(7.4,11.95),'blue',lw=2.6,mutation=14)
label(8.5,11.95,'Selected route: s → a → c → d → t',8.8)
line((3.4,10.65),(7.4,10.65),'line',1.7)
label(8.5,10.65,'Other communication link',8.9)
box(2.2,4.0,23.0,4.4,'blue_light','blue_header',.6,lw=.5)
label(3.35,6.65,'Agents advertise state:',10,'bold')
label(3.35,5.35,'capabilities, load, reliability, protocol',9.7)

# 2 - Coordinator (top middle)
box(33.0,39.1,38.0,25.0,'white','violet',.9,1.4)
box(33.0,59.0,38.0,5.1,'violet_header','violet',.9,1.0)
label(52,62.4,'Lightweight global coordinator',16,'bold',ha='center',family='DejaVu Serif')
label(52,60.6,'hosted on the gateway / proxy agent',9.8,ha='center')
steps=[
    (55.15,1,'Collect event-triggered reports','agent reports if load moves > η, or on fail / recover'),
    (50.15,2,'Compute capability-distance estimates','d(v, c) via multi-source traversal'),
    (45.15,3,'Publish routing guidance','g(v,c) = 1/(1+d(v,c)); recommended next hop n̂(u,c)'),
]
for cy,n,title,sub in steps:
    box(34.2,cy-2.05,35.7,4.20,'violet_light','violet_header',.7,lw=.45)
    number(36.6,cy,n,'violet')
    label(39.3,cy+.8,title,11.1,'bold')
    label(39.3,cy-.9,sub,9.1)
box(34.2,39.8,16.2,3.55,'violet_light','violet_header',.5,lw=.45)
label(42.3,41.60,'Recompute when Σ change ≥ θ,\nor at once on fail / recover',9.15,ha='center',style='italic')
line((51.5,40.15),(51.5,43.0),'violet',.7)
label(52.6,41.6,'Coordinator unavailable: proposed\nlocal SAW/TOPSIS-style fallback',9.1,style='italic')

# 3 - Local routing (bottom middle)
box(31.2,3.0,40.1,33.6,'white','green',.9,lw=1.45)
box(31.2,33.05,40.1,3.55,'green_header','green',.9,lw=1.0)
label(51.2,34.85,'Local glass-box router  (runs at each agent)',15,'bold',ha='center',family='DejaVu Serif')

# Flow on left of local router
flow=[
    (26.0,1,'Deadline-budget filter','Keep candidates satisfying\nΣₜ + T(n) ≤ Bₜ'),
    (18.7,2,'Cost-first','Keep candidates within 1% of\nmin  w(u,n) + d(n, cₜ)'),
    (11.1,3,'Break near-ties, forward','Highest score σ(n) = wᵀx(n)\namong the near-tied candidates'),
]
for yc,n,title,desc in flow:
    box(32.6,yc-3.05,20.8,6.0,'green_light','#BCD7BA',.55,lw=.8)
    number(35.1,yc+1.30,n,'green')
    label(37.2,yc+1.35,title,11,'bold')
    label(34.8,yc-1.0,desc,9.9,linespacing=1.12)
arrow((42.9,22.9),(42.9,21.7),'outline',lw=1.35,mutation=11)
arrow((42.9,15.5),(42.9,14.05),'outline',lw=1.35,mutation=11)

# Ten features summary
box(54.7,10.9,15.25,21.25,'white','green',.65,lw=.85)
box(54.7,29.45,15.25,2.7,'green_header','green',.65,lw=.8)
label(62.3,30.8,'Interpretable features x(n)',9.6,'bold',ha='center')
label(62.3,12.0,'(9 terms; break near-ties only)',7.9,ha='center',style='italic',color='muted')
features=['Capability match','Coordinator recommendation','Global guidance hint',
          'Reliability','Protocol match','Resource','Load',
          'Dead-end','Cost advantage']
for i,s in enumerate(features):
    label(56,27.65-i*1.70,'•  '+s,8.65)
box(32.5,4.0,37.5,3.65,'green_light','green_header',.65,lw=.7)
label(51.25,5.84,'✓ Exact per-hop explanation   |   ✓ Auditable agent claims',
      10.25,'bold',ha='center',color='green')

# 4 - Audit trace (right)
box(77.0,16,22.0,48.1,'white','outline',.85,lw=1.3)
box(77.0,58.8,22.0,5.3,'sand_header','outline',.8,lw=.9)
label(88,61.45,'Audit / explanation record',14,'bold',ha='center',family='DejaVu Serif')
box(78.0,51.7,20.0,5.25,'faint','line',.55,lw=.5)
label(79.05,54.45,'Claims used in one decision;\nan auditor checks them\nagainst outcomes. Illustrative.',9.7,linespacing=1.2)
box(78.0,20.5,20,30.3,'faint','outline',.65,lw=.7)
trace=[
'from=c -> to=d;',
'cap_match=0.000;',
'rec_match=1.000;',
'hint=0.412;',
'reliability=0.887;',
'proto_match=0.000;',
'resource=0.640;',
'load=0.231;',
'dead_end=0.000;',
'cost_advantage=0.000;',
'tie_score=4.128;',
'feasible=2/3;',
'cost_tied=2;',
'budget_left=3.210;',
]
for i,s in enumerate(trace):
    yy=48.8-i*1.93
    label(79.1,yy,f'{i+1:>2}',8.2,color='muted',family='DejaVu Sans Mono')
    label(81.55,yy,'│ '+s,8.6,family='DejaVu Sans Mono')

# Inter-module arrows and explanations
arrow((26.55,53.0),(32.8,53.0),'outline',lw=1.75,mutation=15)
label(29.75,55.0,'event',9,'bold',ha='center')
label(29.75,53.8,'reports',9,'bold',ha='center')
label(29.75,50.8,'Δload > η,\nfail / recover',7.7,ha='center')
arrow((52.0,39.05),(52.0,36.7),'outline',lw=1.75,mutation=15)
label(59.5,37.85,'distance map d + next-hop hint',9.0,ha='center')
arrow((31.1,20.8),(26.65,20.8),'outline',lw=1.75,mutation=15)
label(28.85,23.15,'selected',8.65,'bold',ha='center')
label(28.85,22.05,'next hop',8.65,'bold',ha='center')
arrow((71.45,23.2),(76.75,23.2),'outline',lw=1.75,mutation=15)
label(74.1,26.0,'explanation',8.45,'bold',ha='center')
label(74.1,24.85,'every hop',8.45,'bold',ha='center')

fig.subplots_adjust(left=.01,right=.99,bottom=.01,top=.99)
for ext in ('png','pdf','svg'):
    fig.savefig(BASE.with_suffix('.'+ext),dpi=240,bbox_inches='tight',pad_inches=.12,
                facecolor='white')
plt.close(fig)
print('Created:', BASE.with_suffix('.png'), ',', BASE.with_suffix('.pdf'), 'and', BASE.with_suffix('.svg'))