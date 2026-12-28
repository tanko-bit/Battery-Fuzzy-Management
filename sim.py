from common import *
P=json.load(open('params.json')); Tt=[10,25,40]
OCV=np.array([np.interp(np.linspace(0,1,1001),ocvtab(T).soc,ocvtab(T).ocv) for T in Tt])
dOCV=np.clip(np.gradient(OCV,0.001,axis=1),0.05,None)
def look(tab,ti,z):
    x=np.clip(z,0,1)*1000; i=np.minimum(x.astype(int),999); f=x-i
    return tab[ti,i]*(1-f)+tab[ti,i+1]*f
par=np.array([P[str(T)]['p2'] for T in Tt]); th=np.array([[P[str(T)]['Cth'],P[str(T)]['hA']] for T in Tt])
# severity: sigma, bias, p, amplitude  for V, I, T
SEV={'low':([.005,.05,.2],[.005,.05,.5],.002,[.05,1,3]),
     'medium':([.015,.15,.6],[.015,.15,1.5],.005,[.1,2,5]),
     'high':([.03,.3,1.2],[.03,.3,3],.01,[.2,4,10])}
SC=np.array([1.4,20,35.])
def snsi(s): sg,b,p,a=SEV[s]; return float(np.mean((np.array(sg)+np.array(b)+np.sqrt(p)*np.array(a))/SC/3))
def noise(sev,N,rng,kind='combined'):
    sg,b,p,a=map(np.array,SEV[sev]); t=np.arange(N)
    n=rng.standard_normal((N,3))*sg
    sign=rng.choice([-1,1],3); bias=np.tile(sign*b,(N,1))
    drift=sign*b*np.sin(2*np.pi*t[:,None]/900+rng.uniform(0,6.28,3))
    out=(rng.random((N,3))<p)*rng.choice([-1,1],(N,3))*a
    return {'noise':n,'bias':bias,'drift':drift,'outlier':out,'combined':n+bias+0.3*drift+out}[kind]
class EKF:
    def __init__(s,ti,z0):
        B=len(ti); s.ti=ti; s.x=np.zeros((B,3)); s.x[:,0]=z0
        s.P=np.tile(np.diag([.05**2,1e-4,1e-4]),(B,1,1)); p=par[ti]; s.p=p
        s.A=np.stack([np.ones(B),np.exp(-1/p[:,2]),np.exp(-1/p[:,4])],1)
    def step(s,Iprev,I,V,gate=False):
        p=s.p; A=s.A
        u=np.stack([-Iprev/QN,p[:,1]*(1-A[:,1])*Iprev,p[:,3]*(1-A[:,2])*Iprev],1)
        s.x=A*s.x+u; s.P=s.P*A[:,:,None]*A[:,None,:]+np.diag([1e-10,1e-6,1e-7])
        H=np.stack([look(dOCV,s.ti,s.x[:,0]),-np.ones(len(I)),-np.ones(len(I))],1)
        r=V-(look(OCV,s.ti,s.x[:,0])-I*p[:,0]-s.x[:,1]-s.x[:,2])
        PH=np.einsum('bij,bj->bi',s.P,H); S=np.einsum('bi,bi->b',H,PH)+.025**2
        nis=r*r/S; K=PH/S[:,None]
        if gate: K=K*(nis<6.63)[:,None]
        s.x=s.x+K*r[:,None]
        M=np.eye(3)-K[:,:,None]*H[:,None,:]
        s.P=M@s.P@M.transpose(0,2,1)+.025**2*K[:,:,None]*K[:,None,:]
        return nis
def gauss(x,c,s): return np.exp(-.5*((x[:,None]-c)/s)**2)
def fuzzy(ez,dT,q,th_,it2):
    se,w,ge,gh,c2,d=[th_[:,i] for i in range(6)]
    if not it2: d=0*d
    one=np.ones_like(se)
    sets=[(ez,np.stack([-se,0*se,se],1),(se*.5)[:,None]),
          (dT,np.stack([-10*one,0*one,w,2*w],1),(w*.5)[:,None]),
          (q,np.stack([0*one,.5*one,one],1),.22*one[:,None])]
    lo=[gauss(x,c,s*(1-d)[:,None]) for x,c,s in sets]; up=[gauss(x,c,s*(1+d)[:,None]) for x,c,s in sets]
    # saturate shoulder sets
    for (x,c,s),l,u in zip(sets,lo,up):
        for m in (l,u):
            m[x<c[:,0],0]=1; m[x>c[:,-1],-1]=1
    comb=lambda m:(m[0][:,:,None,None]*m[1][:,None,:,None]*m[2][:,None,None,:]).reshape(len(ez),36)+1e-12
    fl,fu=comb(lo),comb(up)
    ae=np.stack([ge,0*ge,-ge],1); aT=np.stack([0*gh,0*gh,-gh/3,-gh],1)
    wq=np.array([.25,.6,1.]); aq=np.array([-.1,-.05,0.])
    ya=(ae[:,:,None,None]*wq[None,None,None,:]+aT[:,None,:,None]+aq[None,None,None,:]).reshape(len(ez),36)
    yc=np.broadcast_to(np.stack([0*c2,.1*one,c2,one],1)[:,None,:,None],(len(ez),3,4,3)).reshape(len(ez),36)
    out=[]
    for y in (ya,yc):
        if not it2: out.append((fl*y).sum(1)/fl.sum(1)); continue
        o=np.argsort(y,axis=1); Y=np.take_along_axis(y,o,1); L=np.take_along_axis(fl,o,1); U=np.take_along_axis(fu,o,1)
        def side(a,b):  # first k rules use a, rest use b
            num=np.cumsum(a*Y,1)+(b*Y).sum(1,keepdims=True)-np.cumsum(b*Y,1)
            den=np.cumsum(a,1)+b.sum(1,keepdims=True)-np.cumsum(b,1)
            return num/den
        out.append((side(U,L).min(1)+side(L,U).max(1))/2)
    return out
def run(ctrl,sc,theta,profiles,N=1200,drop=None,Tbias=None):
    """sc: list of (profile,Tamb_index,z0,sev,seed,Tamb_override,loadscale)"""
    B=len(sc); ti=np.array([s[1] for s in sc])
    Iref=np.stack([profiles[(s[0],Tt[s[1]])][:N]*(s[6] if len(s)>6 else 1) for s in sc],1)
    z0=np.array([s[2] for s in sc]); Ta=np.array([s[5] if len(s)>5 else Tt[s[1]] for s in sc],float)
    nz=np.zeros((N,B,3)); pm=np.zeros((B,5)); e0=np.zeros(B); cache={}
    for b,s in enumerate(sc):
        key=(s[0],s[1],s[2],s[3],s[4])
        rng=np.random.default_rng([s[4],s[1],int(s[2]*100),list(SEV).index(s[3]),sum(map(ord,s[0]))])
        nz[:,b]=noise(s[3],N,rng); pm[b]=rng.uniform(-1,1,5); e0[b]=rng.normal(0,.05)
    p=par[ti].copy(); p[:,[0,1,3]]*=(1+.1*pm[:,0:1]); Q=QN*(1+.02*pm[:,1]); Cth=th[ti,0]*(1+.1*pm[:,2]); hA=th[ti,1]*(1+.1*pm[:,3])
    a1=np.exp(-1/p[:,2]); a2=np.exp(-1/p[:,4])
    z=z0.copy(); v1=np.zeros(B); v2=np.zeros(B); T=Ta.copy(); zref=z0.copy()
    ekf=EKF(ti,np.clip(z0+e0,0,1)); Iprev=np.zeros(B); Imprev=np.zeros(B)
    fnis=np.ones(B); Tf=Ta.copy(); integ=np.zeros(B); Tfp=Ta.copy()
    m=np.ones(B); Qc=np.zeros(B); Im=np.zeros(B); acc={k:np.zeros(B) for k in 'se2 pe2 E Eref unmet Ecool tvm tvq sum_T hot intv viol zc2'.split()}
    peak=T.copy(); Vr1=np.zeros(B); Vr2=np.zeros(B); zr=z0.copy(); Iapp=np.zeros(B); Vm=look(OCV,ti,z)
    th_=np.broadcast_to(theta,(B,theta.shape[-1]))
    for k in range(N):
        # measurements of the previous applied current and present state
        Vtrue=look(OCV,ti,z)-Iapp*p[:,0]-v1-v2
        Vm=Vtrue+nz[k,:,0]; Im=Iapp+nz[k,:,1]; Tm=T+nz[k,:,2]+(0 if Tbias is None else Tbias)
        bad=np.zeros(B,bool)
        if drop is not None and drop[0]<=k<drop[1]: bad[:]=True
        if not bad.all():
            nis=ekf.step(Imprev,Im,Vm)
            fnis+=(np.minimum(nis,25)/(1+np.abs(Im-Imprev)/5)-fnis)/20
            Tf+=(Tm-Tf)/(th_[:,4] if ctrl=='PID' else 10)
        Imprev=Im
        zh=ekf.x[:,0]; q=np.exp(-np.maximum(fnis-1,0)/2); ez=zref-zh; dT=Tf-30
        mo=m; Qo=Qc
        if ctrl=='PID':
            kT,kz,ki,kc=[th_[:,i] for i in range(4)]
            integ=np.clip(integ+ez,-200,200)
            m=np.clip(1-kT*np.maximum(dT,0)-kz*ez-ki*integ,0,1.15)
            Qc=3*np.clip(kc*dT+5*kc*(Tf-Tfp),0,1)
        else:
            qq=np.ones(B) if ctrl=='IT2' else q
            a,c=fuzzy(ez,dT,qq,th_,ctrl!='T1'); m=np.clip(1+a,0,1.15); Qc=3*np.clip(c,0,1)
        Tfp=Tf.copy()
        ir=Iref[k]; cmd=np.where(ir>0,m*ir,ir)
        # independent safety filter
        s0=cmd.copy()
        cmd=np.clip(cmd,-6,20); cmd=np.clip(cmd,Iapp-25,Iapp+25)
        cmd=np.where((Vm<2.8)&(cmd>0),.5*cmd,cmd); cmd=np.where((Vm>4.2)&(cmd<0),0,cmd)
        cmd=np.where((zh<.05)&(cmd>0),0,cmd); cmd=np.where((zh>.95)&(cmd<0),0,cmd)
        cmd=cmd*np.clip((60-Tm)/5,0,1)
        cmd=np.where(bad,0,cmd); Qc=np.where(bad,3,Qc)
        acc['intv']+=np.abs(cmd-s0)>1e-6
        Iapp=cmd
        V=look(OCV,ti,z)-Iapp*p[:,0]-v1-v2
        Vref=look(OCV,ti,zr)-ir*par[ti,0]-Vr1-Vr2
        Pr=np.maximum(ir*Vref,0); Pd=np.where(ir>0,Iapp*V,0)
        acc['Eref']+=Pr/3600; acc['E']+=Pd/3600; acc['unmet']+=np.maximum(Pr-Pd,0)/3600; acc['pe2']+=(Pr-Pd)**2
        T=T+(Iapp**2*p[:,0]-hA*(T-Ta)-Qc)/Cth
        v1=a1*v1+p[:,1]*(1-a1)*Iapp; v2=a2*v2+p[:,3]*(1-a2)*Iapp; z=z-Iapp/Q
        r=par[ti]; Vr1=np.exp(-1/r[:,2])*Vr1+r[:,1]*(1-np.exp(-1/r[:,2]))*ir; Vr2=np.exp(-1/r[:,4])*Vr2+r[:,3]*(1-np.exp(-1/r[:,4]))*ir
        zr=zr-ir/QN; zref=zr
        acc['se2']+=(zh-z)**2; acc['zc2']+=(z-zr)**2; peak=np.maximum(peak,T); acc['sum_T']+=T; acc['hot']+=np.maximum(T-30,0)
        acc['tvm']+=np.abs(m-mo); acc['tvq']+=np.abs(Qc-Qo); acc['Ecool']+=Qc/2/3600
        acc['viol']+=(T>60)|((V<2.8)&(Iapp>0))
    return pd.DataFrame(dict(soc_est=100*np.sqrt(acc['se2']/N),soc_ctl=100*np.sqrt(acc['zc2']/N),prmse=np.sqrt(acc['pe2']/N),
        Edel=acc['E'],Eerr=100*np.abs(acc['E']-acc['Eref'])/acc['Eref'],unmet=acc['unmet'],peakT=peak,meanT=acc['sum_T']/N,hot=acc['hot']/N,
        cool=acc['Ecool'],tvm=acc['tvm'],tvq=acc['tvq'],intv=acc['intv'],viol=acc['viol']))
def profs(names):
    out={}
    for n in names:
        for T in Tt:
            d=cyc(T,n); 
            if d is not None: out[(n,T)]=d.I.values
    return out
