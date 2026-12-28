from sim3 import *
KINDS=['offset','stuck','spikes','burst']
def vfault(sc,profiles,N=1200):
    """Voltage-sensor faults from 400 to 520 s. sc[b][3] holds the base severity, kinds[b] the fault."""
    E=np.zeros((N,len(sc),3))
    for b,(s,k) in enumerate(sc):
        r=np.random.default_rng([9,s[4],s[1],int(s[2]*100),sum(map(ord,s[0]+k))]); n=120; sg=r.choice([-1,1])
        if k=='offset': E[400:520,b,0]=0.2*sg
        if k=='spikes': E[400:520,b,0]=(r.random(n)<.2)*r.choice([-1,1],n)*.5
        if k=='burst': E[400:520,b,0]=r.standard_normal(n)*.1
    return E
def confidence(sc0,profiles,seeds,th_,qm):
    sc=[((n,i,z,'medium',s),k) for n,i in sc0 for z in (.5,.8) for k in KINDS for s in seeds]
    base=[x[0] for x in sc]; E=vfault(sc,profiles)
    stuck=np.array([x[1]=='stuck' for x in sc]); out=[]
    for lab,c,kw in [('C','IT2',{}),('D','RA',{'qmap':qm}),('C+gate','IT2',{'obs':'gate'}),('D+gate','RA',{'qmap':qm,'obs':'gate'})]:
        d=run(c,base,th_[c],profiles,extra=E,stuck=stuck,**kw)
        out.append(d.assign(ctrl=lab,kind=[x[1] for x in sc],seed=[x[0][4] for x in sc]))
    return pd.concat(out)
