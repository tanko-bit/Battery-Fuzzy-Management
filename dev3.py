from sim3 import *
th_={k:np.array(v) for k,v in json.load(open('theta.json')).items()}; F=json.load(open('frozen.json')); qm=(F['selected'],np.array(F['params']))
train=profs(['Mixed1','Mixed2'])
# voltage-limit margin, development data
sc=[('Mixed%d'%n,i,.2,s,4000+k) for n in (1,2) for i in range(3) for s in SEV for k in range(5)]
for m in []:
    d=run('RA',sc,th_['RA'],train,qmap=qm,safety='new',margin=m); print('margin',m,'violating runs',int((d.vv>0).sum()),'samples',int(d.vv.sum()),'unmet %.4f'%d.unmet.mean())
d=run('RA',sc,th_['RA'],train,qmap=qm); print('old filter: violating runs',int((d.vv>0).sum()),len(sc),int(d.vv.sum()),d.unmet.mean())
# bias-state process noise, development data
data=[(T,n,cyc(T,n)) for T in (10,25,40) for n in ('Mixed1','Mixed2')]
def replay(E,data,sev,kind,seeds,base):
    L=max(len(c[2]) for c in data); B=len(data)*len(seeds); V=np.zeros((L,B)); I=V.copy(); Z=V.copy(); M=V.astype(bool); ti=np.zeros(B,int); e0=np.zeros(B); meta=[]; b=0
    for j,(T,n,d) in enumerate(data):
        for s in seeds:
            rng=np.random.default_rng([base,s,j]); N=len(d); nz=noise(sev,N,rng,kind); e0[b]=rng.normal(0,.05)
            V[:N,b]=d.V+nz[:,0]; I[:N,b]=d.I+nz[:,1]; Z[:N,b]=d.SOC; M[:N,b]=1; ti[b]=Tt.index(T); meta.append((T,n,s)); b+=1
    e=E(ti,np.clip(Z[0]+e0,0,1)); Ip=np.zeros(B); est=np.zeros((L,B))
    for k in range(L): e.step(Ip,I[k],V[k]); Ip=I[k]; est[k]=e.x[:,0]
    return pd.DataFrame(meta,columns=['T','cycle','seed']).assign(rmse=100*np.sqrt(((est-Z)**2*M).sum(0)/M.sum(0)))
if __name__=='__main__':
    base={(k):replay(EKF,data,'medium',k,range(5),1).rmse.mean() for k in ('noise','bias','combined')}; print('EKF',{k:round(v,2) for k,v in base.items()})
    for qb in [1e-9,1e-8,1e-7,1e-6]:
        for pb in [.01,.04]:
            BiasEKF.qb=qb; BiasEKF.pb=pb
            r={k:replay(BiasEKF,data,'medium',k,range(5),1).rmse.mean() for k in base}; print(qb,pb,{k:round(v,2) for k,v in r.items()},flush=True)
