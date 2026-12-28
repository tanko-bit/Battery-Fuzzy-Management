s=open('sim2.py').read()
def sub(a,b):
    global s; assert s.count(a)==1,a; s=s.replace(a,b)
sub("P=json.load(open('params.json')); Tt=[10,25,40]","import common; common.TEMPS[0]='0degC'\nP=json.load(open('params.json')); Tt=[10,25,40,0]")
sub("qmap=None,trace=None):","qmap=None,trace=None,extra=None,obs='ekf',safety='orig',margin=0.05,rs=1.0,qs_=1.0,hs=1.0,group=1):")
sub("    a1=np.exp(-1/p[:,2]); a2=np.exp(-1/p[:,4])\n","""    p[:,[0,1,3]]*=np.reshape(rs,(-1,1)); Q=Q*qs_; hA=hA*hs
    if extra is not None: nz=nz+extra
    if group>1: nz[:,:,1]=np.repeat(nz[:,::group,1],group,1)   # one shared current sensor
    a1=np.exp(-1/p[:,2]); a2=np.exp(-1/p[:,4])
""")
sub("ekf=EKF(ti,np.clip(z0+e0,0,1)); Iprev","ekf=(BiasEKF if obs=='bias' else EKF)(ti,np.clip(z0+e0,0,1)); Vf=None; latch=np.zeros(B,bool); Iprev")
sub("nis=ekf.step(Imprev,Im,Vm)","nis=ekf.step(Imprev,Im,Vm,gate=(obs=='gate'))")
sub("zh=ekf.x[:,0]; q=","""zh=ekf.x[:,0]
        if group>1:  # supervisor and filter act on the weakest / hottest cell of the string
            G=lambda a,f:np.repeat(f(a.reshape(-1,group),1),group)
            zs=G(zh,np.min); Tg=G(Tf,np.max)
        else: zs,Tg=zh,Tf
        q=""")
sub("ez=zref-zh; dT=Tf-30","ez=zref-zs; dT=Tg-30")
sub("cmd=cmd*np.clip((60-Tm)/5,0,1)","""cmd=cmd*np.clip((60-Tm)/5,0,1)
        if safety=='new':   # model and measurement based current limit, latched cut-off
            x=ekf.x; pn=ekf.p; R=pn[:,0]+pn[:,1]
            Vf=Vm if Vf is None else Vf+(Vm-Vf)/3
            a_1=np.exp(-1/pn[:,2]); a_2=np.exp(-1/pn[:,4])
            Imod=(look(OCV,ti,np.clip(x[:,0]-.03,0,1))-x[:,1]*a_1-x[:,2]*a_2-2.8-margin)/R
            Imea=Iapp+(np.minimum(Vm,Vf)-2.8-margin)/R
            lim=np.maximum(np.minimum(Imod,Imea),0)
            latch=np.where(Vf<2.8+margin/2,True,np.where(Vf>3.1,False,latch))
            cmd=np.where(cmd>0,np.where(latch,0,np.minimum(cmd,lim)),cmd)
        if group>1:
            cmd=np.where(G(cmd,np.min)<cmd,G(cmd,np.min),cmd); Qc=G(Qc,np.max)""")
sub("acc['viol']+=(T>60)|((V<2.8)&(Iapp>0))","acc['viol']+=(T>60)|((V<2.8)&(Iapp>0)); acc['vv']+=(V<2.8)&(Iapp>0); acc['vt']+=T>60")
sub("'tvm tvq sum_T hot intv viol zc2'","'tvm tvq sum_T hot intv viol zc2 vv vt'") if "'tvm tvq sum_T hot intv viol zc2'" in s else sub("tvm tvq sum_T hot intv viol zc2","tvm tvq sum_T hot intv viol zc2 vv vt")
sub("viol=acc['viol']))","viol=acc['viol'],vv=acc['vv'],vt=acc['vt']))")
s+='''
class BiasEKF:
    """EKF with a fourth state: current-sensor bias b (true current = measured - b)."""
    qb=1e-7; pb=0.04
    def __init__(s,ti,z0):
        B=len(ti); s.ti=ti; s.x=np.zeros((B,4)); s.x[:,0]=z0; p=par[ti]; s.p=p
        s.P=np.tile(np.diag([.05**2,1e-4,1e-4,s.pb]),(B,1,1))
        s.A=np.stack([np.ones(B),np.exp(-1/p[:,2]),np.exp(-1/p[:,4]),np.ones(B)],1)
    def step(s,Iprev,I,V,gate=False):
        p=s.p; B=len(I); G=np.stack([-np.ones(B)/QN,p[:,1]*(1-s.A[:,1]),p[:,3]*(1-s.A[:,2]),np.zeros(B)],1)
        F=np.zeros((B,4,4)); F[:,range(4),range(4)]=s.A; F[:,:,3]-=G; F[:,3,3]=1
        s.x=s.A*s.x+G*(Iprev-s.x[:,3])[:,None]
        s.P=F@s.P@F.transpose(0,2,1)+np.diag([1e-10,1e-6,1e-7,s.qb])
        H=np.stack([look(dOCV,s.ti,s.x[:,0]),-np.ones(B),-np.ones(B),p[:,0]],1)
        r=V-(look(OCV,s.ti,s.x[:,0])-(I-s.x[:,3])*p[:,0]-s.x[:,1]-s.x[:,2])
        PH=np.einsum('bij,bj->bi',s.P,H); S=np.einsum('bi,bi->b',H,PH)+.025**2
        K=PH/S[:,None]; s.x=s.x+K*r[:,None]; s.x[:,3]=np.clip(s.x[:,3],-1,1)
        M=np.eye(4)-K[:,:,None]*H[:,None,:]
        s.P=M@s.P@M.transpose(0,2,1)+.025**2*K[:,:,None]*K[:,None,:]
        return r*r/S
'''
def sub3(a,b):
    global s; assert s.count(a)==1,a; s=s.replace(a,b)
sub3("group=1):","group=1,stuck=None,nocool=False):")
m="        Vm=Vtrue+nz[k,:,0]; Im=Iapp+nz[k,:,1]; Tm=T+nz[k,:,2]+(0 if Tbias is None else Tbias)\n"
sub3(m,m+"        if stuck is not None:\n            if k<=400: Vhold=Vm.copy()\n            elif k<520: Vm=np.where(stuck,Vhold,Vm)\n")
sub3("cmd=np.where(G(cmd,np.min)<cmd,G(cmd,np.min),cmd); Qc=G(Qc,np.max)","cmd=np.where(ir>0,G(cmd,np.min),G(cmd,np.max)); Qc=G(Qc,np.max)")
i="        acc['intv']+=np.abs(cmd-s0)>1e-6\n"
sub3(i,i+"        if nocool: Qc=0*Qc\n")
open('sim3.py','w').write(s)
