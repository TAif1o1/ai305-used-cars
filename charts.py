from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd
R=Path(__file__).resolve().parent / "results"
F=R/"figures"
F.mkdir(exist_ok=True)
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"axes.spines.top":False,"axes.spines.right":False,
                     "axes.spines.left":False,"axes.spines.bottom":False,"axes.labelcolor":"#233942",
                     "xtick.color":"#36545a","ytick.color":"#36545a","axes.titlecolor":"#143d44",
                     "axes.titleweight":"bold","savefig.facecolor":"white","axes.axisbelow":True})
teal="#087d76"; ink="#103e48"; mist="#b5cccb"; gold="#af671e"

def save(fig,name):
    fig.tight_layout(pad=1.2)
    fig.savefig(F/(name+".png"),dpi=165,bbox_inches="tight")
    plt.close(fig)

def bars(series,name,xlabel,format_string,highlight=None):
    fig,ax=plt.subplots(figsize=(7.4,3.5))
    ax.barh(series.index,series,color=[teal if i==highlight else mist for i in series.index],height=.64)
    ax.invert_yaxis()
    ymax=max(series.max(),1e-6)
    for i,v in enumerate(series): ax.text(v+ymax*.015,i,format_string.format(v),va="center",color=ink,fontsize=10)
    ax.set_xlim(0,ymax*1.23);ax.set_xlabel(xlabel);ax.grid(axis="x",alpha=.18)
    save(fig,name)

p=pd.read_csv(R/"price_by_feature.csv")
bars(p[(p.feature=="Options") & (p.level!="(missing)")].set_index("level").loc[["Standard","Semi Full","Full"],"median_SAR"].div(1000),
     "trim_price","Median asking price (thousand SAR)","{:.0f}","Full")
scores=pd.read_csv(R/"Price_scores.csv")
bars(scores.set_index("model").MAE.sort_values().div(1000),"regression","Mean absolute error (thousand SAR)","{:.1f}","SVR")
pred=pd.read_csv(R/"Price_predictions.csv")
fig,ax=plt.subplots(figsize=(7.1,4.1))
ax.scatter(pred.actual/1000,pred.predicted/1000,alpha=.42,s=11,color=teal,linewidths=0)
maximum=max(pred.actual.max(),pred.predicted.max())/1000*1.03
ax.plot([0,maximum],[0,maximum],linestyle="--",color=gold,linewidth=1)
ax.set(xlabel="Listed asking price (thousand SAR)",ylabel="SVR estimate (thousand SAR)",xlim=(0,maximum),ylim=(0,maximum))
ax.grid(alpha=.18);save(fig,"residual")
gear=pd.read_csv(R/"Gear_Type_scores.csv").set_index("model");trim=pd.read_csv(R/"Options_scores.csv").set_index("model")
fig,ax=plt.subplots(figsize=(7.8,3.7))
y=np.arange(len(gear)); w=.34
ax.barh(y-w/2,gear.F1_macro,height=w,label="Transmission",color=teal)
ax.barh(y+w/2,trim.F1_macro,height=w,label="Trim level",color=gold)
ax.set_yticks(y,gear.index);ax.invert_yaxis();ax.set_xlim(0,1.01);ax.grid(axis="x",alpha=.2)
ax.set_xlabel("Held-out macro-F1");ax.legend(loc="lower right",frameon=False);save(fig,"classification")
for target,frame in [("Gear_Type",gear),("Options",trim)]:
    winner=frame[frame.selected].index[0].replace(" ","_")
    matrix=pd.read_csv(R/f"{target}_{winner}_matrix.csv",index_col=0)
    fig,ax=plt.subplots(figsize=(5.1,3.6));frac=matrix.div(matrix.sum(axis=1),axis=0)
    ax.imshow(frac,cmap="BuGn",vmin=0,vmax=1,aspect="auto")
    for i in range(len(matrix)):
        for j in range(len(matrix.columns)):
            ax.text(j,i,f"{matrix.iloc[i,j]:,}\n{frac.iloc[i,j]:.0%}",ha="center",va="center",color="white" if frac.iloc[i,j]>.62 else ink,fontweight="bold")
    ax.set_xticks(range(len(matrix.columns)),matrix.columns);ax.set_yticks(range(len(matrix)),matrix.index)
    ax.set_xlabel("Predicted");ax.set_ylabel("Recorded");save(fig,target+"_confusion")

