s=open('sim3.py').read()
for a,b in [("common.TEMPS[0]='0degC'","common.TEMPS.update({0:'0degC',-10:'n10degC',-20:'n20degC'})"),("Tt=[10,25,40,0]","Tt=[10,25,40,0,-10,-20]"),
  ("(BiasEKF if obs=='bias' else EKF)","{'bias':BiasEKF,'switch':SwitchEKF}.get(obs,EKF)")]:
    assert s.count(a)==1,a; s=s.replace(a,b)
s+='\nclass SwitchEKF:\n    """Plain EKF and bias-state EKF in parallel; use the bias one only while a bias is detected."""\n    th=0.1; tau=200\n    def __init__(s,ti,z0):\n        s.a=EKF(ti,z0); s.b=BiasEKF(ti,z0); s.p=s.a.p; B=len(ti); s.bf=np.zeros(B); s.on=np.zeros(B,bool); s.x=s.a.x.copy()\n    def step(s,Iprev,I,V,gate=False):\n        n=s.a.step(Iprev,I,V,gate); s.b.step(Iprev,I,V)\n        s.bf+=(s.b.x[:,3]-s.bf)/s.tau\n        s.on=np.where(np.abs(s.bf)>s.th,True,np.where(np.abs(s.bf)<0.7*s.th,False,s.on))\n        s.x=np.where(s.on[:,None],s.b.x[:,:3],s.a.x); return n\n'
open('sim4.py','w').write(s)
