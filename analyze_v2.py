"""Audit the paired DAgger comparison and map the collision neighborhoods."""
from pathlib import Path
import json
import pandas as pd
import numpy as np
import yaml
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from PIL import Image
from prepare import ROOT, UPSTREAM
from analyze import summarize

OUT = ROOT/'benchmarks/v2'
FIG = ROOT/'docs/images/v2'
METHODS = ['route_dagger', 'preview_dagger', 'guarded_dagger']
SPLITS = {'original': ('', 8), 'extra': ('extra', 12), 'holdout': ('holdout', 16)}
KEYS = ['split','train_seed','track','episode']


def read():
    frames = []
    for split, (folder,n) in SPLITS.items():
        for seed in range(3):
            base = ROOT/'results/v2'/folder
            for method in METHODS:
                dest = base/f'{method}-{seed}'
                df = pd.read_csv(dest/'eval.csv')
                assert set(df.method)=={method} and set(df.train_seed)=={seed}
                assert set(zip(df.track, df.episode))=={(t,i) for t in ('train','transfer') for i in range(n)}
                assert len(df)==2*n
                frames.append(df.assign(split=split))
            assert (base/f'guarded_dagger-{seed}/policy.pt').read_bytes()==(base/f'preview_dagger-{seed}/policy.pt').read_bytes()
            if split=='original':
                for m in METHODS[:2]:
                    path = ROOT/'results'/('main' if m==METHODS[0] else 'v2')/f'{m}-{seed}/run.json'
                    meta = json.loads(path.read_text())
                    assert (meta['expert_labels'],meta['optimizer_updates']) == (6000,3250)
    d = pd.concat(frames,ignore_index=True)
    assert d.groupby(KEYS)[['start_fraction','offset_m','yaw_error_rad']].nunique().eq(1).all().all()
    return d


def cases(d, baseline, filename):
    failures = d[(d.method==baseline)&(d.collision==1)]
    assert (failures.track=='train').all()
    folder = UPSTREAM/'imitation_learning/map/example_map'
    spec = yaml.safe_load((folder/'example_map.yaml').read_text())
    x,y,_ = spec['origin']
    img = np.flipud(np.array(Image.open(folder/spec['image']).convert('L')))>128
    h,w = img.shape
    dx = spec['resolution']
    cols = 3 if len(failures)==6 else 2
    rows = (len(failures)+cols-1)//cols
    fig,axes = plt.subplots(rows,cols,figsize=(12,5.4),layout='constrained')
    for ax,case in zip(axes.flat, failures.itertuples()):
        ax.imshow(img,origin='lower',extent=[x,x+w*dx,y,y+h*dx],interpolation='nearest',
                  cmap=ListedColormap(['#c9d6e1','#fafbfc']))
        for method,col,label in [(baseline,'#bd522b','Previous policy'),(METHODS[-1],'#008474','With speed cap')]:
            f=ROOT/'results/v2'/SPLITS[case.split][0]/f'{method}-{case.train_seed}/trajectories.json'
            item=next(t for t in json.loads(f.read_text()) if t['track']=='train' and t['episode']==case.episode)
            pts=np.array(item['path'])
            if method==baseline:
                ax.plot(*np.array(item['centerline']).T,ls='--',color='#577290',lw=1.4,label='Reference')
                cx,cy=pts[-1]
                ax.scatter(cx,cy,marker='x',c=col,s=95,zorder=6,lw=2.5)
            ax.plot(*pts.T,color=col,lw=2,ls='-' if method!=baseline else '--',label=label)
        ax.set(xlim=(cx-5,cx+5),ylim=(cy-2.15,cy+2.15),aspect='equal')
        ax.set_title(f'{case.split}   seed {case.train_seed}   reset {case.episode}',fontsize=12)
        ax.axis('off')
    fig.legend(*axes.flat[0].get_legend_handles_labels(),loc='outside lower center',ncol=3,frameon=False)
    fig.savefig(FIG/filename,dpi=175)
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    FIG.mkdir(exist_ok=True,parents=True)
    df=read()
    df.to_csv(OUT/'runs.csv',index=False)
    summary=pd.concat([summarize(t).assign(split=k) for k,t in df.groupby('split',sort=False)])
    summary.to_csv(OUT/'summary.csv',index=False)
    df.groupby(['split','method','track','train_seed']).agg(laps=('finished','sum'),collisions=('collision','sum'),
        rmse=('rmse_m','mean'),time_s=('lap_time_s','mean')).to_csv(OUT/'by-seed.csv')
    pairs = df.pivot(index=KEYS,columns='method',values=['finished','collision','rmse_m','lap_time_s'])
    new=pairs.xs(METHODS[-1],axis=1,level=1)
    paired=pd.concat([(new-pairs.xs(m,axis=1,level=1)).add_prefix('vs_'+m+'_') for m in METHODS[:2]],axis=1)
    paired.to_csv(OUT/'paired.csv')
    paired.groupby(level=['split','track']).mean().to_csv(OUT/'mean-delta.csv')
    cases(df,METHODS[0],'route-failures.png')
    cases(df,METHODS[1],'preview-failures.png')
    print(summary.to_string(index=False))


if __name__=='__main__':
    main()
