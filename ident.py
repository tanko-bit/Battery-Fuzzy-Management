from common import *
from scipy.optimize import least_squares
def ocvf(T):
    o=ocvtab(T); s=o.soc.values; v=o.ocv.values
    return lambda z: np.interp(z,s,v)
def rc(I,R,tau):
    a=np.exp(-1/tau); return lfilter([R*(1-a)],[1,-a],np.r_[0,I[:-1]])
def vmodel(p,I,z,f,order):
    v=f(z)-I*p[0]-rc(I,p[1],p[2])
    if order==2: v-=rc(I,p[3],p[4])
    return v
params={}; rows=[]
for T in TEMPS:
    f=ocvf(T); tr=cyc(T,'Mixed1'); I=tr.I.values; z=tr.SOC.values
    par={}
    for order in (1,2):
        x0=[.02,.015,20]+([.02,600] if order==2 else [])
        lb=[1e-3,1e-4,1]+([1e-4,60] if order==2 else [])
        ub=[.3,.3,200]+([.5,5000] if order==2 else [])
        r=least_squares(lambda p:vmodel(p,I,z,f,order)-tr.V.values,x0,bounds=(lb,ub))
        par[order]=r.x
    p=par[2]
    # thermal
    Ta=tr['T'].values[0]
    def tm(q):
        C,hA=q; a=1-hA/C
        return Ta+lfilter([1/C],[1,-a],np.r_[0,I[:-1]**2*p[0]])
    th=least_squares(lambda q:tm(q)-tr['T'].values,[45,.1],bounds=([5,.005],[500,2])).x
    params[T]=dict(p1=par[1].tolist(),p2=p.tolist(),Cth=th[0],hA=th[1])
    for name in ['Mixed1','UDDS','HWFET','LA92','US06']:
        d=cyc(T,name)
        if d is None: continue
        e1=vmodel(par[1],d.I.values,d.SOC.values,f,1)-d.V.values
        e2=vmodel(p,d.I.values,d.SOC.values,f,2)-d.V.values
        Ta=d['T'].values[0]; et=tm(th) if name=='Mixed1' else Ta+lfilter([1/th[0]],[1,-(1-th[1]/th[0])],np.r_[0,d.I.values[:-1]**2*p[0]])
        et=et-d['T'].values
        rows.append(dict(T=T,cycle=name,n=len(d),v1=1000*np.sqrt(np.mean(e1**2)),v2=1000*np.sqrt(np.mean(e2**2)),vmax=1000*abs(e2).max(),trmse=np.sqrt(np.mean(et**2)),tmax=abs(et).max(),dT=d['T'].max()-Ta,Imax=d.I.max(),Imin=d.I.min()))
json.dump(params,open('params.json','w'))
r=pd.DataFrame(rows); r.to_csv('valid.csv',index=False); print(r.round(2).to_string())
for T,p in params.items(): print(T,np.round(p['p2'],4),p['Cth'],p['hA'])
