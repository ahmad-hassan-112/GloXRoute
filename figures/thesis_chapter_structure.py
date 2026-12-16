import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from pathlib import Path

plt.rcParams.update({'font.family':'DejaVu Sans','svg.fonttype':'none','pdf.fonttype':42})
fig, ax = plt.subplots(figsize=(12, 11))
fig.patch.set_facecolor('white')
ax.set(xlim=(0,12), ylim=(0,11)); ax.axis('off'); ax.set_aspect('equal')
NAVY='#17324D'; TEAL='#087F82'; GOLD='#A96B20'; MUTED='#52687A'; LINE='#72899A'

def card(x,y,w,h,n,title,details,accent=NAVY,tag=None):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.015,rounding_size=.13',facecolor='white',edgecolor=accent,linewidth=1.25,zorder=3))
    ax.add_patch(FancyBboxPatch((x+.16,y+h-.58),.47,.38,boxstyle='round,pad=.02,rounding_size=.07',facecolor=accent,edgecolor='none',zorder=4))
    ax.text(x+.395,y+h-.39,f'{n:02d}',ha='center',va='center',color='white',fontsize=11,weight='bold',zorder=5)
    ax.text(x+.79,y+h-.39,title,ha='left',va='center',fontsize=12,weight='bold',color=NAVY,zorder=5,linespacing=1.12)
    ax.plot([x+.18,x+w-.18],[y+h-.76,y+h-.76],color='#DCE4EA',lw=.8,zorder=4)
    ax.text(x+.25,y+h-.88,details,ha='left',va='top',fontsize=10.1,color=MUTED,linespacing=1.4,zorder=5)
    if tag: ax.text(x+w-.18,y+.16,tag,ha='right',va='bottom',fontsize=9,weight='bold',color=accent,zorder=5)

def path(points, dashed=False, color=LINE):
    for a,b in zip(points[:-2],points[1:-1]):
        ax.plot([a[0],b[0]],[a[1],b[1]],color=color,lw=1.5,ls='--' if dashed else '-',zorder=2)
    ax.add_patch(FancyArrowPatch(points[-2],points[-1],arrowstyle='-|>',mutation_scale=13,color=color,linewidth=1.5,linestyle='--' if dashed else '-',shrinkA=0,shrinkB=0,zorder=2))

def label(x,y,s): ax.text(x,y,s,fontsize=8.5,color=MUTED,ha='center',va='center',bbox=dict(facecolor='white',edgecolor='none',pad=1.5),zorder=6)

# Foundation: sequential dependencies
card(2.15,9.25,7.7,1.25,1,'Introduction','Background  •  Research questions  •  Contributions')
card(2.15,7.65,7.7,1.25,2,'Related Work and Theoretical Foundations','IoA protocols  •  Routing methods  •  Interpretability  •  Research gaps')
card(2.15,6.05,7.7,1.25,3,'System Model and Problem Formulation','Agent graph  •  Task deadlines  •  Hop cost  •  Evaluation metrics')
path([(6,9.25),(6,8.90)]); path([(6,7.65),(6,7.30)])
# Research contributions
card(.25,2.95,5.05,2.35,4,'Design and Implementation\nof GloXRoute','Global coordinator\nDeadline-budget filter\nInterpretable local scoring\nExplanation records',TEAL,'Q1')
card(6.7,2.95,5.05,2.35,5,'Robustness of the\nHybrid Architecture','Degraded routing mode\nAdaptive refresh policy\nDynamic load and agent churn\nGuidance verification',GOLD,'Q2')
path([(6,6.05),(6,5.68),(2.775,5.68),(2.775,5.30)])
path([(6,5.68),(9.225,5.68),(9.225,5.30)])
path([(5.3,4.1),(6.7,4.1)],color=TEAL); label(6,4.35,'Core design')
# Evaluation and conclusion
card(2.15,1.00,7.7,1.52,6,'Experimental Evaluation and Prototype Validation','Baseline comparisons  •  Ablation and scalability\nExplanation audit  •  A2A/MCP prototype',TEAL,'Q3')
path([(2.775,2.95),(2.775,2.73),(6,2.73),(6,2.52)])
path([(9.225,2.95),(9.225,2.73),(6,2.73),(6,2.52)])
# Expand the canvas for the final chapter.
ax.set_ylim(-.7,11)
card(2.15,-.55,7.7,1.22,7,'Conclusion and Future Work','Findings  •  Limitations  •  Future directions')
path([(6,1.00),(6,.67)])
# Shared model and metrics feed evaluation directly.
path([(9.85,6.67),(11.95,6.67),(11.95,1.78),(9.85,1.78)],dashed=True)
label(10.87,6.88,'Common model and metrics')
ax.text(6,10.8,'THESIS STRUCTURE & RESEARCH RELATIONSHIPS',ha='center',va='center',fontsize=11,weight='bold',color=NAVY)
fig.subplots_adjust(left=.025,right=.975,bottom=.025,top=.975)
output = Path(__file__).resolve().parent.parent / 'figs'   # project figs/ folder
output.mkdir(exist_ok=True)
for ext in ('png','svg'):
    fig.savefig(output / f'Figure_2_Chapter_Structure.{ext}',dpi=600,bbox_inches='tight',pad_inches=.12,facecolor='white')
plt.show()
