import pandas as pd,numpy as np,json
from scipy.stats import wilcoxon,t
r=pd.read_csv('replay.csv'); print(r.groupby(['sev','kind','method'])[['rmse','mae']].mean().round(2))
g=r.groupby(['sev','kind','method','seed']).rmse.mean().groupby(level=[0,1,2]).agg(['mean','std']); print(g.round(2))
d=pd.read_csv('closed.csv')
for m in ['soc_ctl','peakT','Eerr','tvm','unmet','prmse']:
    a=d.groupby(['seed','ctrl'])[m].mean().unstack()
    for o in ['PID','T1','IT2']:
        x=a.RA-a[o]; h=t.ppf(.975,19)*x.std()/20**.5
        print(m,o,round(x.mean(),4),round(x.mean()-h,4),round(x.mean()+h,4),wilcoxon(x).pvalue if x.abs().sum()>0 else 1,round(x.mean()/x.std(),2))
w=d.pivot_table(index=['profile','ti','z0','sev','seed'],columns='ctrl',values='Eerr'); ok=(w<=10).all(axis=1); print('matched',ok.sum(),len(ok))
print(d.set_index(['profile','ti','z0','sev','seed'])[ok.reindex(d.set_index(['profile','ti','z0','sev','seed']).index).values].groupby('ctrl')[['peakT','tvm','soc_ctl','Eerr','Edel']].mean())
print(d.groupby(['ctrl','z0'])[['viol','Eerr','intv']].mean()); print(d.groupby(['ti','ctrl'])[['peakT','cool']].mean())
print(d.assign(any=d.viol>0).groupby('ctrl')['any'].mean())
print(pd.read_csv('stress.csv').groupby(['ctrl'])[['peakT','meanT','cool','Eerr','unmet','tvm','viol','intv']].mean().T)
f=pd.read_csv('fault.csv'); print(f.groupby('case')[['peakT','viol','intv','unmet']].agg(['mean','max']).T)
print(json.load(open('timing.json')))
