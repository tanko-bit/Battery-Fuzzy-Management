from sim4 import *
BiasEKF.qb=1e-8; BiasEKF.pb=0.01
def replay(E,data,sev,kind,seeds,base):
    L=max(len(c[2]) for c in data); B=len(data)*len(seeds); V=np.zeros((L,B)); I=V.copy(); Z=V.copy(); M=V.astype(bool); ti=np.zeros(B,int); e0=np.zeros(B); meta=[]; b=0
    for j,(T,n,d) in enumerate(data):
        for s in seeds:
            rng=np.random.default_rng([base,s,j]); N=len(d); nz=noise(sev,N,rng,kind); e0[b]=rng.normal(0,.05)
            V[:N,b]=d.V+nz[:,0]; I[:N,b]=d.I+nz[:,1]; Z[:N,b]=d.SOC; M[:N,b]=1; ti[b]=Tt.index(T); meta.append((T,n,s)); b+=1
    e=E[0](ti,np.clip(Z[0]+e0,0,1)); Ip=np.zeros(B); est=np.zeros((L,B))
    for k in range(L): e.step(Ip,I[k],V[k],E[1]); Ip=I[k]; est[k]=e.x[:,0]
    return pd.DataFrame(meta,columns=['T','cycle','seed']).assign(rmse=100*np.sqrt(((est-Z)**2*M).sum(0)/M.sum(0)))
if __name__=='__main__':
    data=[(T,n,cyc(T,n)) for T in (10,25,40) for n in ('Mixed1','Mixed2')]
    K=('noise','bias'); f=lambda E:{k:round(float(replay(E,data,'medium',k,range(5),21).rmse.mean()),2) for k in K}
    print('EKF',f((EKF,False))); print('always bias',f((BiasEKF,False)))
    for th in [.05,.08,.12,.18]:
        for tau in [100,300,900]:
            SwitchEKF.th=th; SwitchEKF.tau=tau; print(th,tau,f((SwitchEKF,False)),flush=True)
