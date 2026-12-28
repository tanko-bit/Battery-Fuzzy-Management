from faults import vfault,KINDS
from sim4 import *
from dev4 import replay
from scipy.stats import wilcoxon
th_={k:np.array(v) for k,v in json.load(open('theta.json')).items()}; C=th_['IT2']
BiasEKF.qb=1e-8; BiasEKF.pb=.01; SwitchEKF.th=.08; SwitchEKF.tau=900
names=['UDDS','HWFET','LA92','US06']; cold=profs(names)
def paired(d,x,y,col='soc_ctl'):
    a=d.groupby(['seed','ctrl'])[col].mean().unstack(); z=a[x]-a[y]; h=2.04*z.std()/len(z)**.5
    return dict(x=round(float(a[x].mean()),4),y=round(float(a[y].mean()),4),diff=float(z.mean()),lo=float(z.mean()-h),hi=float(z.mean()+h),p=float(wilcoxon(z).pvalue),pct=float(100*z.mean()/a[y].mean()))
out={}
# A
sc=[((n,i,z,'medium',s),k) for n in names for i in (4,5) for z in (.5,.8) for k in KINDS+['none'] for s in range(32)]
base=[x[0] for x in sc]; E=vfault(sc,cold); stuck=np.array([x[1]=='stuck' for x in sc]); res=[]
for lab,o in [('EKF','ekf'),('gate','gate')]:
    d=run('IT2',base,C,cold,extra=E,stuck=stuck,obs=o,safety='new'); res.append(d.assign(ctrl=lab,kind=[x[1] for x in sc],seed=[x[0][4] for x in sc],ti=[x[0][1] for x in sc]))
a=pd.concat(res); a.to_csv('A.csv',index=False)
out['A_fault']=paired(a[a.kind!='none'],'gate','EKF'); out['A_none']=paired(a[a.kind=='none'],'gate','EKF')
print(a.groupby(['kind','ctrl']).soc_ctl.mean().unstack().round(3)); print(a.groupby(['ti','ctrl']).soc_ctl.mean().unstack().round(3))
# B
data=[(T,n,cyc(T,n)) for T in (-10,-20) for n in names]; data=[c for c in data if c[2] is not None]; rows=[]
for kind,sev in [('noise','medium'),('bias','medium'),('combined','high')]:
    for lab,e in [('EKF',(EKF,False)),('gate',(EKF,True)),('switch',(SwitchEKF,False))]:
        rows.append(replay(e,data,sev,kind,range(20),31).assign(kind=kind,method=lab))
b=pd.concat(rows); b.to_csv('B.csv',index=False); print(len(data),'cycles'); print(b.groupby(['kind','method']).rmse.mean().unstack().round(2))
# C
SEV['noiseonly']=(SEV['medium'][0],[0,0,0],0,[0,0,0])
for tag,sev in [('C_bias','medium'),('C_noise','noiseonly')]:
    sc=[(n,i,z,sev,s) for n in names for i in (4,5) for z in (.5,.8) for s in range(100,132)]; res=[]
    for lab,o in [('EKF','ekf'),('switch','switch')]:
        d=run('IT2',sc,C,cold,obs=o,safety='new'); res.append(d.assign(ctrl=lab,seed=[x[4] for x in sc]))
    c=pd.concat(res); c.to_csv(tag+'.csv',index=False); out[tag]=paired(c,'switch','EKF')
    print(tag,c.groupby('ctrl')[['soc_est','soc_ctl','Eerr']].mean().round(3))
# D
sc=[(n,i,z,'medium',s,T,1.5) for i,T in [(3,0),(4,-10),(5,-20)] for n in ['UDDS','US06'] for z in (.2,.5) for s in range(10)]
res=[]
for health,cp,rr in [('new',1,1),('80% SOH',.8,1.2),('70% SOH',.7,1.47)]:
    for case in ['none','dropout','Tbias','Voffset']:
        kw={'dropout':{'drop':(300,600)},'Tbias':{'Tbias':-10}}.get(case,{})
        if case=='Voffset': E=np.zeros((1200,len(sc),3)); E[:,:,0]=.2; kw={'extra':E}
        for lab,sf in [('original','orig'),('revised','new')]:
            d=run('IT2',sc,C,cold,safety=sf,margin=.05,rs=rr,qs_=cp,**kw)
            res.append(d.assign(health=health,case=case,filt=lab,T=[x[5] for x in sc]))
d=pd.concat(res); d.to_csv('D.csv',index=False); d['n']=d.vv>0
g=d.groupby(['filt','health','case'])[['n','vv']].sum(); print(g); print(d.groupby(['filt','T'])[['vv','unmet','peakT']].agg({'vv':'sum','unmet':'mean','peakT':'max'}))
json.dump(out,open('summary2.json','w'),indent=1); print(json.dumps(out,indent=1))
