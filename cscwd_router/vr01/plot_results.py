"""Render a standalone scientific risk-coverage figure from saved CPU results."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main(directory):
    directory=Path(directory)
    result=json.loads((directory/'analysis.json').read_text())
    curves=list(csv.DictReader((directory/'risk_coverage.csv').open()))
    colors={'B1':'#2563eb','B2_entropy':'#dc6b25'}
    labels={'B1':'B1: in-frame score','B2_entropy':'B2: entropy only'}
    fig,axes=plt.subplots(1,2,figsize=(10.5,4),layout='constrained')
    ax=axes[0]
    for name in colors:
        rows=[r for r in curves if r['method']==name]
        ax.plot([100*float(r['coverage']) for r in rows],[100*float(r['risk']) for r in rows],
                color=colors[name],label=labels[name],lw=1.8)
    ax.axvline(50,color='#777777',lw=1,ls='--')
    ax.set(xlabel='Point coverage (% of all queries)',ylabel='Joint point error rate (%)',
           title='GR-02 C / VAT full test',xlim=(0,100),ylim=(0,60))
    ax.grid(alpha=.18);ax.legend(frameon=False,fontsize=9)
    ax=axes[1]
    main_points=[next(p for p in result['points'] if p['method']==name and p['target_coverage']==.5)
                 for name in colors]
    outside=[p['actual_outside']/p['count']*100 for p in main_points]
    miss=[p['inside_miss']/p['count']*100 for p in main_points]
    ax.bar([0,1],outside,color='#718096',width=.55,label='Actually out of frame')
    ax.bar([0,1],miss,bottom=outside,color='#c68b43',width=.55,label='Inside, L2 > 0.1')
    for i,p in enumerate(main_points):
        ax.text(i,100*p['risk']+.7,f"{100*p['risk']:.2f}%",ha='center',fontsize=10)
    ax.set(xticks=[0,1],xticklabels=['B1','B2 entropy'],ylabel='Errors / selected queries (%)',
           title='Matched 50% coverage: 15,989 points each',ylim=(0,40))
    ax.legend(frameon=False,fontsize=9);ax.grid(axis='y',alpha=.18)
    for suffix in ('png','pdf','svg'):
        fig.savefig(directory/f'risk_coverage.{suffix}',dpi=180)
    plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('result_dir');main(parser.parse_args().result_dir)
