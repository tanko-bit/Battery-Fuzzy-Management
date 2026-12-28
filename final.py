from faults import *
from dev3 import replay
from scipy.stats import wilcoxon
th_={k:np.array(v) for k,v in json.load(open('theta.json')).items()}; F=json.load(open('frozen.json')); qm=(F['selected'],np.array(F['params']))
BiasEKF.qb=1e-8; BiasEKF.pb=0.01
# R1
cold=profs(['UDDS','HWFET','LA92','US06'])
p=confidence([(n,3) for n in ['UDDS','HWFET','LA92','US06']],cold,range(32),th_,qm); p.to_csv('r1.csv',index=False)
print('R1\n',p.groupby('ctrl')[['soc_ctl','soc_est','Eerr','unmet','tvm']].mean().round(4)); print(p.groupby(['kind','ctrl']).soc_ctl.mean().unstack().round(4))
a=p.groupby(['seed','ctrl']).soc_ctl.mean().unstack()
for x,y in [('D','C'),('D+gate','C+gate'),('C+gate','C')]:
    z=a[x]-a[y]; h=2.04*z.std()/32**.5; print(x,'-',y,round(z.mean(),4),round(z.mean()-h,4),round(z.mean()+h,4),wilcoxon(z).pvalue,'pct',round(100*z.mean()/a[y].mean(),1))
# R2
test=profs(['UDDS','US06','LA92'])
res=[]
for prof in ['US06','LA92']:
    sc=[(prof,2,z,'medium',s,55,2.0) for z in (.2,.8) for s in range(7000,7020)]
    for case,kw in [('none',{}),('dropout',{'drop':(300,600)}),('Tbias',{'Tbias':-10})]:
        for lab,sf in [('old','orig'),('new','new')]:
            d=run('RA',sc,th_['RA'],test,qmap=qm,safety=sf,margin=0.05,**kw)
            res.append(d.assign(profile=prof,case=case,filt=lab,z0=[x[2] for x in sc]))
r=pd.concat(res); r.to_csv('r2.csv',index=False)
print('R2\n',r.groupby(['filt','case','z0'])[['vv','unmet','Eerr']].mean().round(3)); print(r.assign(v=r.vv>0).groupby('filt')[['v']].sum(), r.groupby('filt').vv.sum())
# R3
data=[(T,n,cyc(T,n)) for T in (0,10,25,40) for n in ['UDDS','HWFET','LA92','US06']]; data=[c for c in data if c[2] is not None]
rows=[]
for kind in ['noise','bias','combined']:
    for sev in SEV:
        for lab,E in [('EKF',EKF),('Bias EKF',BiasEKF)]:
            rows.append(replay(E,data,sev,kind,range(20),8).assign(kind=kind,sev=sev,method=lab))
b=pd.concat(rows); b.to_csv('r3.csv',index=False); print('R3',len(data),'cycles\n',b.groupby(['kind','sev','method']).rmse.mean().unstack().round(2))
# R4
pk=profs(['US06','LA92']); HS=[1,.7,.5,.5,.7,1]
res=[]
for health,cap_,rr in [('new',1.0,1.0),('80% SOH',.8,1.2),('70% SOH',.7,1.47)]:
    sc=[(prof,2,.8,'medium',s*10+c,40,2.0) for prof in ['US06','LA92'] for s in range(20) for c in range(6)]
    for lab,ct,kw,sf in [('PID','PID',{},'new'),('C','IT2',{},'new'),('D','RA',{'qmap':qm},'new'),('D old filter','RA',{'qmap':qm},'orig')]:
        d=run(ct,sc,th_[ct],pk,group=6,hs=np.tile(HS,40),rs=rr,qs_=cap_,safety=sf,margin=0.05,**kw)
        g=d.groupby(np.arange(len(d))//6).agg(peakT=('peakT','max'),vt=('vt','max'),vv=('vv','max'),unmet=('unmet','sum'),Eerr=('Eerr','mean'),cool=('cool','sum'))
        res.append(g.assign(health=health,ctrl=lab))
k=pd.concat(res); k.to_csv('r4.csv',index=False); print('R4\n',k.groupby(['health','ctrl'],sort=False)[['peakT','vt','vv','unmet','Eerr','cool']].mean().round(2)); print(k.groupby(['health','ctrl'],sort=False)[['peakT','vt','vv']].max())
