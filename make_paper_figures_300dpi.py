"""
make_paper_figures_300dpi.py
============================
Re-draws Figs. 4-7 of the paper as PNG at 300 dpi (or any --dpi) in a few seconds, WITHOUT any data, models or
other scripts. It needs only Python + numpy + matplotlib. The numbers are the final results of the study, embedded
below (taken from the reports of rsna_04 ... rsna_05, the same numbers as in the paper tables):

    fig_sanity_check_<dpi>dpi.png               Fig. 4  model-randomization test (Spearman, 95% CI)
    fig_fidelity_<dpi>dpi.png                   Fig. 5  Insertion - Deletion
    fig_localization_<dpi>dpi.png               Fig. 6  Pointing Game, IoU, bbox-IoU
    fig_pointing_game_prior_split_<dpi>dpi.png  Fig. 7  Pointing Game when the Prior misses / hits a box
(Fig. 1, the study design, is drawn by make_pipeline_figure.py.)

Usage:
    python make_paper_figures_300dpi.py
    python make_paper_figures_300dpi.py --dpi 600 --dest my_folder
If you rerun the pipeline, update RESULTS below with the new numbers.
"""
import os, json, argparse
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

_ap = argparse.ArgumentParser()
_ap.add_argument('--dpi', type=int, default=300)
_ap.add_argument('--dest', default='figures_300dpi')
_args = _ap.parse_args()
DPI, DEST = _args.dpi, _args.dest
os.makedirs(DEST, exist_ok=True)
def out(name): return os.path.join(DEST, f'{name}_{DPI}dpi.png')

# ---------------------------------------------------------------- final results (embedded)
RESULTS = r'''{"sanity":[{"model":"ResNet50","method":"Grad-CAM","n":40,"mean":-0.037,"lo":-0.109,"hi":0.035,"frac":0.0,"pass":true},{"model":"ResNet50","method":"Grad-CAM++","n":40,"mean":0.901,"lo":0.884,"hi":0.917,"frac":1.0,"pass":false},{"model":"ResNet50","method":"Score-CAM","n":40,"mean":0.816,"lo":0.776,"hi":0.852,"frac":0.975,"pass":false},{"model":"DenseNet121","method":"Grad-CAM","n":40,"mean":0.015,"lo":-0.065,"hi":0.094,"frac":0.05,"pass":true},{"model":"DenseNet121","method":"Grad-CAM++","n":40,"mean":0.85,"lo":0.82,"hi":0.876,"frac":1.0,"pass":false},{"model":"DenseNet121","method":"Score-CAM","n":40,"mean":0.866,"lo":0.826,"hi":0.902,"frac":1.0,"pass":false},{"model":"EfficientNetB0","method":"Grad-CAM","n":40,"mean":-0.135,"lo":-0.213,"hi":-0.061,"frac":0.0,"pass":true},{"model":"EfficientNetB0","method":"Grad-CAM++","n":40,"mean":0.894,"lo":0.876,"hi":0.909,"frac":1.0,"pass":false},{"model":"EfficientNetB0","method":"Score-CAM","n":40,"mean":0.778,"lo":0.712,"hi":0.833,"frac":0.925,"pass":false}],"fid":{"ResNet50":{"n":100,"p_blur":0.042,"p_orig":0.741,"Grad-CAM":{"ins":0.666,"del":0.493,"id":0.173,"lo":0.152,"hi":0.194},"Grad-CAM++":{"ins":0.639,"del":0.514,"id":0.125,"lo":0.102,"hi":0.148},"Score-CAM":{"ins":0.616,"del":0.535,"id":0.081,"lo":0.06,"hi":0.102},"Random":{"ins":0.694,"del":0.694,"id":0.0,"lo":-0.005,"hi":0.006},"Center":{"ins":0.572,"del":0.603,"id":-0.032,"lo":-0.059,"hi":-0.005},"Prior":{"ins":0.58,"del":0.608,"id":-0.029,"lo":-0.056,"hi":-0.002}},"DenseNet121":{"n":100,"p_blur":0.159,"p_orig":0.78,"Grad-CAM":{"ins":0.703,"del":0.536,"id":0.166,"lo":0.149,"hi":0.184},"Grad-CAM++":{"ins":0.66,"del":0.581,"id":0.079,"lo":0.058,"hi":0.099},"Score-CAM":{"ins":0.624,"del":0.604,"id":0.02,"lo":-0.0,"hi":0.04},"Random":{"ins":0.79,"del":0.785,"id":0.004,"lo":-0.001,"hi":0.01},"Center":{"ins":0.579,"del":0.654,"id":-0.075,"lo":-0.099,"hi":-0.052},"Prior":{"ins":0.613,"del":0.65,"id":-0.037,"lo":-0.061,"hi":-0.014}},"EfficientNetB0":{"n":100,"p_blur":0.602,"p_orig":0.803,"Grad-CAM":{"ins":0.782,"del":0.59,"id":0.192,"lo":0.168,"hi":0.215},"Grad-CAM++":{"ins":0.713,"del":0.683,"id":0.03,"lo":0.005,"hi":0.056},"Score-CAM":{"ins":0.691,"del":0.683,"id":0.008,"lo":-0.017,"hi":0.034},"Random":{"ins":0.758,"del":0.757,"id":0.001,"lo":-0.004,"hi":0.005},"Center":{"ins":0.645,"del":0.672,"id":-0.027,"lo":-0.055,"hi":0.001},"Prior":{"ins":0.655,"del":0.698,"id":-0.043,"lo":-0.07,"hi":-0.017}}},"loc":{"pg":{"ResNet50|Grad-CAM":[0.61,0.557,0.667],"ResNet50|Grad-CAM++":[0.447,0.39,0.503],"ResNet50|Score-CAM":[0.19,0.147,0.237],"DenseNet121|Grad-CAM":[0.567,0.51,0.623],"DenseNet121|Grad-CAM++":[0.253,0.203,0.303],"DenseNet121|Score-CAM":[0.25,0.203,0.3],"EfficientNetB0|Grad-CAM":[0.41,0.353,0.467],"EfficientNetB0|Grad-CAM++":[0.227,0.18,0.273],"EfficientNetB0|Score-CAM":[0.33,0.277,0.383],"baseline|Random":[0.129,0.114,0.144],"baseline|Center":[0.17,0.127,0.21],"baseline|Prior":[0.637,0.583,0.693]},"iou":{"ResNet50|Grad-CAM":[0.197,0.183,0.211],"ResNet50|Grad-CAM++":[0.225,0.212,0.239],"ResNet50|Score-CAM":[0.172,0.158,0.187],"DenseNet121|Grad-CAM":[0.22,0.206,0.234],"DenseNet121|Grad-CAM++":[0.169,0.157,0.183],"DenseNet121|Score-CAM":[0.197,0.183,0.212],"EfficientNetB0|Grad-CAM":[0.147,0.134,0.161],"EfficientNetB0|Grad-CAM++":[0.113,0.101,0.126],"EfficientNetB0|Score-CAM":[0.169,0.153,0.186],"baseline|Random":[0.114,0.107,0.122],"baseline|Center":[0.264,0.248,0.28],"baseline|Prior":[0.304,0.289,0.321]},"energy":{"ResNet50|Grad-CAM":[0.292,0.273,0.312],"ResNet50|Grad-CAM++":[0.228,0.213,0.244],"ResNet50|Score-CAM":[0.192,0.178,0.206],"DenseNet121|Grad-CAM":[0.238,0.222,0.254],"DenseNet121|Grad-CAM++":[0.184,0.171,0.198],"DenseNet121|Score-CAM":[0.2,0.186,0.215],"EfficientNetB0|Grad-CAM":[0.196,0.181,0.212],"EfficientNetB0|Grad-CAM++":[0.215,0.199,0.233],"EfficientNetB0|Score-CAM":[0.222,0.204,0.241],"baseline|Random":[0.146,0.135,0.157],"baseline|Center":[0.228,0.212,0.245],"baseline|Prior":[0.36,0.338,0.385]},"bbox":{"ResNet50|Grad-CAM":[0.264,0.243,0.285],"ResNet50|Grad-CAM++":[0.196,0.182,0.211],"ResNet50|Score-CAM":[0.13,0.118,0.142],"DenseNet121|Grad-CAM":[0.212,0.193,0.23],"DenseNet121|Grad-CAM++":[0.121,0.111,0.133],"DenseNet121|Score-CAM":[0.131,0.121,0.142],"EfficientNetB0|Grad-CAM":[0.188,0.168,0.208],"EfficientNetB0|Grad-CAM++":[0.151,0.131,0.172],"EfficientNetB0|Score-CAM":[0.167,0.148,0.186],"baseline|Random":[0.111,0.104,0.119],"baseline|Center":[0.179,0.168,0.191],"baseline|Prior":[0.333,0.309,0.358]},"border":{"ResNet50|Grad-CAM":[0.259,0.244,0.274],"ResNet50|Grad-CAM++":[0.283,0.277,0.289],"ResNet50|Score-CAM":[0.345,0.337,0.354],"DenseNet121|Grad-CAM":[0.338,0.327,0.349],"DenseNet121|Grad-CAM++":[0.352,0.346,0.357],"DenseNet121|Score-CAM":[0.294,0.289,0.3],"EfficientNetB0|Grad-CAM":[0.424,0.412,0.436],"EfficientNetB0|Grad-CAM++":[0.332,0.318,0.345],"EfficientNetB0|Score-CAM":[0.288,0.274,0.303],"baseline|Random":[0.439,0.438,0.44],"baseline|Center":[0.208,0.208,0.208],"baseline|Prior":[0.037,0.037,0.037]}},"beyond":{"prior_misses":{"n":109,"ResNet50|Grad-CAM":{"pg":[0.477,0.385,0.569],"diff":0.396,"p":8.38e-08,"sig":"***","diff_c":0.284,"p_c":1.41e-05,"sig_c":"***"},"ResNet50|Grad-CAM++":{"pg":[0.339,0.248,0.431],"diff":0.259,"p":0.00272,"sig":"**","diff_c":0.147,"p_c":0.163,"sig_c":"ns"},"ResNet50|Score-CAM":{"pg":[0.193,0.119,0.266],"diff":0.112,"p":1.0,"sig":"ns","diff_c":0.0,"p_c":1.0,"sig_c":"ns"},"DenseNet121|Grad-CAM":{"pg":[0.523,0.431,0.615],"diff":0.442,"p":8.68e-09,"sig":"***","diff_c":0.33,"p_c":7.27e-06,"sig_c":"***"},"DenseNet121|Grad-CAM++":{"pg":[0.229,0.156,0.312],"diff":0.149,"p":1.0,"sig":"ns","diff_c":0.037,"p_c":1.0,"sig_c":"ns"},"DenseNet121|Score-CAM":{"pg":[0.202,0.128,0.275],"diff":0.121,"p":1.0,"sig":"ns","diff_c":0.009,"p_c":1.0,"sig_c":"ns"},"EfficientNetB0|Grad-CAM":{"pg":[0.358,0.266,0.45],"diff":0.277,"p":0.000521,"sig":"***","diff_c":0.165,"p_c":0.116,"sig_c":"ns"},"EfficientNetB0|Grad-CAM++":{"pg":[0.183,0.119,0.257],"diff":0.103,"p":1.0,"sig":"ns","diff_c":-0.009,"p_c":1.0,"sig_c":"ns"},"EfficientNetB0|Score-CAM":{"pg":[0.239,0.165,0.321],"diff":0.158,"p":1.0,"sig":"ns","diff_c":0.046,"p_c":1.0,"sig_c":"ns"}},"prior_hits":{"n":191,"ResNet50|Grad-CAM":{"pg":[0.686,0.618,0.749],"diff":0.53,"p":3.73e-22,"sig":"***","diff_c":0.529,"p_c":4.05e-23,"sig_c":"***"},"ResNet50|Grad-CAM++":{"pg":[0.508,0.44,0.576],"diff":0.352,"p":1.8e-12,"sig":"***","diff_c":0.351,"p_c":1.12e-11,"sig_c":"***"},"ResNet50|Score-CAM":{"pg":[0.188,0.136,0.246],"diff":0.032,"p":1.0,"sig":"ns","diff_c":0.031,"p_c":1.0,"sig_c":"ns"},"DenseNet121|Grad-CAM":{"pg":[0.592,0.524,0.66],"diff":0.436,"p":1.92e-17,"sig":"***","diff_c":0.435,"p_c":3.28e-17,"sig_c":"***"},"DenseNet121|Grad-CAM++":{"pg":[0.267,0.204,0.33],"diff":0.111,"p":1.0,"sig":"ns","diff_c":0.11,"p_c":0.156,"sig_c":"ns"},"DenseNet121|Score-CAM":{"pg":[0.277,0.22,0.34],"diff":0.121,"p":1.0,"sig":"ns","diff_c":0.12,"p_c":0.0683,"sig_c":"ns"},"EfficientNetB0|Grad-CAM":{"pg":[0.44,0.372,0.508],"diff":0.284,"p":3.64e-09,"sig":"***","diff_c":0.283,"p_c":3.49e-08,"sig_c":"***"},"EfficientNetB0|Grad-CAM++":{"pg":[0.251,0.194,0.314],"diff":0.095,"p":1.0,"sig":"ns","diff_c":0.094,"p_c":0.492,"sig_c":"ns"},"EfficientNetB0|Score-CAM":{"pg":[0.382,0.314,0.45],"diff":0.226,"p":8.77e-06,"sig":"***","diff_c":0.225,"p_c":1.1e-05,"sig_c":"***"}}}}'''
R = json.loads(RESULTS)

# ---------------------------------------------------------------- figures (same code as the paper figures)
M=['ResNet50','DenseNet121','EfficientNetB0']; ML={'ResNet50':'ResNet50','DenseNet121':'DenseNet121','EfficientNetB0':'EfficientNet-B0'}
ME=['Grad-CAM','Grad-CAM++','Score-CAM']
C={'Grad-CAM':'#2b6a99','Grad-CAM++':'#e08a1e','Score-CAM':'#5a9e4b'}
BC={'Random':'#888888','Center':'#444444','Prior':'#b03030'}
LS={'Random':':','Center':'--','Prior':'-.'}
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'font.family':'DejaVu Sans'})

# ---- Fig 4 sanity
fig,ax=plt.subplots(figsize=(7.2,3.6))
w=0.26
for j,me in enumerate(ME):
    xs=[];ys=[];lo=[];hi=[]
    for i,m in enumerate(M):
        r=[s for s in R['sanity'] if s['model']==m and s['method']==me][0]
        xs.append(i+(j-1)*w); ys.append(r['mean']); lo.append(r['mean']-r['lo']); hi.append(r['hi']-r['mean'])
    ax.bar(xs,ys,w*0.92,yerr=[lo,hi],capsize=2.5,color=C[me],label=me,edgecolor='black',linewidth=0.5)
ax.axhline(0.5,color='black',ls='--',lw=1); ax.text(-0.45,0.52,'pass threshold (0.5)',ha='left',va='bottom',fontsize=8)
ax.axhline(0,color='black',lw=0.6)
ax.set_xticks(range(3)); ax.set_xticklabels([ML[m] for m in M]); ax.set_ylabel('Spearman correlation\n(trained vs. randomized head)')
ax.set_ylim(-0.3,1.05)
fig.legend(ncol=3,loc='lower center',frameon=False,bbox_to_anchor=(0.5,-0.01))
plt.tight_layout(rect=(0,0.07,1,1)); plt.savefig(out('fig_sanity_check'),dpi=DPI); plt.close()

# ---- Fig 5 fidelity
fig,axs=plt.subplots(1,3,figsize=(9.2,3.6),sharey=True)
allc=ME+['Random','Center','Prior']
colors={**C,**{'Random':'#bbbbbb','Center':'#888888','Prior':'#555555'}}
for ax,m in zip(axs,M):
    d=R['fid'][m]
    for k,c in enumerate(allc):
        v=d[c]
        ax.bar(k,v['id'],0.75,yerr=[[v['id']-v['lo']],[v['hi']-v['id']]],capsize=2.5,color=colors[c],edgecolor='black',linewidth=0.5,hatch='//' if c in ('Random','Center','Prior') else None)
    ax.axhline(0,color='black',lw=0.6); ax.set_title(ML[m],fontsize=10)
    ax.set_xticks(range(6)); ax.set_xticklabels(['Grad-CAM','Grad-CAM++','Score-CAM','Random','Center','Prior'],fontsize=8,rotation=45,ha='right')
axs[0].set_ylabel('Insertion − Deletion\n(probability space)')
plt.tight_layout(); plt.savefig(out('fig_fidelity'),dpi=DPI); plt.close()

# ---- Fig 6 localization
fig,axs=plt.subplots(1,3,figsize=(9.6,3.7))
for ax,(met,ttl) in zip(axs,[('pg','Pointing Game'),('iou','IoU (mean, t = 0.3–0.7)'),('bbox','bbox-IoU (t = 0.5)')]):
    for j,me in enumerate(ME):
        xs=[];ys=[];lo=[];hi=[]
        for i,m in enumerate(M):
            v=R['loc'][met][f'{m}|{me}']; xs.append(i+(j-1)*0.26); ys.append(v[0]); lo.append(v[0]-v[1]); hi.append(v[2]-v[0])
        ax.bar(xs,ys,0.24,yerr=[lo,hi],capsize=2,color=C[me],edgecolor='black',linewidth=0.5,label=me)
    for b in ['Random','Center','Prior']:
        ax.axhline(R['loc'][met][f'baseline|{b}'][0],color=BC[b],ls=LS[b],lw=1.4,label=f'{b} baseline')
    ax.set_xticks(range(3)); ax.set_xticklabels([ML[m] for m in M],fontsize=8); ax.set_title(ttl,fontsize=10); ax.set_ylim(0,0.75 if met=='pg' else 0.42)
h,l=axs[0].get_legend_handles_labels()
fig.legend(h,l,ncol=6,loc='lower center',frameon=False,bbox_to_anchor=(0.5,-0.01),fontsize=8)
plt.tight_layout(rect=(0,0.08,1,1)); plt.savefig(out('fig_localization'),dpi=DPI); plt.close()

# ---- Fig 7 beyond prior
fig,axs=plt.subplots(1,2,figsize=(8.6,3.6),sharey=True)
for ax,(g,ttl) in zip(axs,[('prior_misses',f"Prior misses all boxes (n = {R['beyond']['prior_misses']['n']})"),('prior_hits',f"Prior hits a box (n = {R['beyond']['prior_hits']['n']})")]):
    for j,me in enumerate(ME):
        xs=[];ys=[];lo=[];hi=[]
        for i,m in enumerate(M):
            v=R['beyond'][g][f'{m}|{me}']['pg']; xs.append(i+(j-1)*0.26); ys.append(v[0]); lo.append(v[0]-v[1]); hi.append(v[2]-v[0])
        ax.bar(xs,ys,0.24,yerr=[lo,hi],capsize=2,color=C[me],edgecolor='black',linewidth=0.5,label=me)
    ax.set_xticks(range(3)); ax.set_xticklabels([ML[m] for m in M],fontsize=8); ax.set_title(ttl,fontsize=10)
rand={'prior_misses':0.081,'prior_hits':0.156}; cen={'prior_misses':0.193,'prior_hits':0.157}
for ax,g in zip(axs,['prior_misses','prior_hits']):
    ax.axhline(rand[g],color=BC['Random'],ls=':',lw=1.4,label='Random baseline'); ax.axhline(cen[g],color=BC['Center'],ls='--',lw=1.4,label='Center baseline')
    ax.set_ylim(0,0.8)
axs[1].axhline(1.0,color='white',lw=0)
axs[0].set_ylabel('Pointing Game accuracy')
h,l=axs[0].get_legend_handles_labels()
fig.legend(h,l,ncol=5,loc='lower center',frameon=False,bbox_to_anchor=(0.5,-0.01),fontsize=8)
plt.tight_layout(rect=(0,0.08,1,1)); plt.savefig(out('fig_pointing_game_prior_split'),dpi=DPI); plt.close()

print('done: files are in',DEST)
