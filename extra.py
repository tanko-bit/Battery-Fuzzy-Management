from sim import *
import time
from scipy.stats import wilcoxon, t as tdist
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
# 1. replay of injected faults on measured data
cyc_list=[(T,n,cyc(T,n)) for T in Tt for n in ['UDDS','HWFET','LA92','US06']]
cyc_list=[c for c in cyc_list if c[2] is not None]
L=max(len(c[2]) for c in cyc_list); seeds=20
conds=[('low','combined'),('medium','combined'),('high','combined'),('medium','noise'),('medium','bias'),('medium','drift'),('medium','outlier')]
rows=[]
for ci,(sev,kind) in enumerate(conds):
    B=len(cyc_list)*seeds; V=np.zeros((L,B)); I=V.copy(); Z=V.copy(); M=np.zeros((L,B),bool)
    ti=np.zeros(B,int); e0=np.zeros(B); meta=[]; b=0
    for j,(T,n,d) in enumerate(cyc_list):
        for s in range(seeds):
            rng=np.random.default_rng([s,j]); N=len(d); nz=noise(sev,N,rng,kind); e0[b]=rng.normal(0,.05)
            V[:N,b]=d.V+nz[:,0]; I[:N,b]=d.I+nz[:,1]; Z[:N,b]=d.SOC; M[:N,b]=True; ti[b]=Tt.index(T); meta.append((T,n,s)); b+=1
    z0=np.clip(Z[0]+e0,0,1)
    cc=z0-np.vstack([np.zeros(B),np.cumsum(I[:-1],0)/QN])
    errs={'Coulomb counting':cc-Z}
    for name,g in [('EKF',False),('Gated EKF',True)]:
        e=EKF(ti,z0); est=np.zeros((L,B)); Ip=np.zeros(B)
        for k in range(L): e.step(Ip,I[k],V[k],g); Ip=I[k]; est[k]=e.x[:,0]
        errs[name]=est-Z
    for name,er in errs.items():
        rm=100*np.sqrt((er**2*M).sum(0)/M.sum(0)); mae=100*(abs(er)*M).sum(0)/M.sum(0)
        df=pd.DataFrame(meta,columns=['T','cycle','seed']).assign(rmse=rm,mae=mae,sev=sev,kind=kind,method=name); rows.append(df)
    print(sev,kind,flush=True)
pd.concat(rows).to_csv('replay.csv',index=False)
# 2. exploratory thermal stress + 3. fault injection
th_={k:np.array(v) for k,v in json.load(open('theta.json')).items()}
test=profs(['UDDS','US06'])
sc=[('US06',2,.8,s,seed,45,2.0) for s in SEV for seed in range(20)]
st=[]
for c in th_:
    d=run(c,sc,th_[c],test); st.append(d.assign(ctrl=c,sev=[x[3] for x in sc],seed=[x[4] for x in sc]))
pd.concat(st).to_csv('stress.csv',index=False)
sc=[('US06',2,z,'medium',seed,55,2.0) for z in (.2,.8) for seed in range(20)]
fi=[]
for lab,kw in [('No injected fault',{}),('All sensors invalid, 300-600 s',{'drop':(300,600)}),('Temperature sensor reads 10 °C low',{'Tbias':-10})]:
    d=run('RA',sc,th_['RA'],test,**kw); fi.append(d.assign(case=lab))
pd.concat(fi).to_csv('fault.csv',index=False)
# timing (single cell, unoptimised Python)
tm={}
for c in th_:
    t=time.perf_counter(); run(c,sc[:1],th_[c],test); tm[c]=(time.perf_counter()-t)/1200*1000
json.dump(tm,open('timing.json','w'))
