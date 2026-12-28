from sim2 import *
from scipy.stats import wilcoxon
th_={k:np.array(v) for k,v in json.load(open('theta.json')).items()}; F=json.load(open('frozen.json'))
qm=(F['selected'],np.array(F['params'])); test=profs(['HWFET','LA92'])
keys=[('HWFET',0),('HWFET',2),('LA92',1),('LA92',2)]; SV=['low','medium','high','shift']
sc=[(n,i,z,s,seed) for n,i in keys for z in (.2,.5,.8) for s in SV for seed in range(100,120)]
res=[]
for lab,c,kw in [('PID','PID',{}),('T1 new','T1',{'qmap':qm}),('C','IT2',{}),('D old','RA',{}),('D new','RA',{'qmap':qm})]:
    d=run(c,sc,th_[c],test,**kw); res.append(pd.concat([pd.DataFrame(sc,columns=['profile','ti','z0','sev','seed']),d],axis=1).assign(ctrl=lab))
d=pd.concat(res); d.to_csv('heldout.csv',index=False); print('runs per controller',len(sc))
M=['soc_ctl','Eerr','tvm','prmse','unmet','viol']
print(d.groupby('ctrl')[M].mean().round(3).to_string())
print(d.groupby(['sev','ctrl'])[M[:3]].mean().round(3).to_string())
rows=[]
for sev in ['all','high','shift']:
    x=d if sev=='all' else d[d.sev==sev]
    for m in M[:3]:
        a=x.groupby(['seed','ctrl'])[m].mean().unstack()
        for o in ['D old','C','T1 new','PID']:
            z=a['D new']-a[o]; h=2.093*z.std()/20**.5
            rows.append([sev,m,o,z.mean(),z.mean()-h,z.mean()+h,wilcoxon(z).pvalue])
r=pd.DataFrame(rows,columns='sev metric vs diff lo hi p'.split())
o=np.argsort(r.p.values); adj=np.maximum.accumulate(r.p.values[o]*(len(r)-np.arange(len(r)))).clip(max=1); r.loc[o,'holm']=adj
r.to_csv('heldout_paired.csv',index=False); print(r.round(5).to_string())
h=d[d.sev=='high'].groupby('ctrl')[M[:3]].mean()
print('TV reduction %',100*(1-h.tvm['D new']/h.tvm['D old']),'SOC diff',h.soc_ctl['D new']-h.soc_ctl['C'],'Eerr diff',h.Eerr['D new']-h.Eerr['C'])
