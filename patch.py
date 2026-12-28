s=open('sim.py').read()
def sub(a,b):
    global s; assert s.count(a)==1,a; s=s.replace(a,b)
sub("def run(ctrl,sc,theta,profiles,N=1200,drop=None,Tbias=None):","def run(ctrl,sc,theta,profiles,N=1200,drop=None,Tbias=None,qmap=None,trace=None):")
sub("""        rng=np.random.default_rng([s[4],s[1],int(s[2]*100),list(SEV).index(s[3]),sum(map(ord,s[0]))])
        nz[:,b]=noise(s[3],N,rng);""","""        rng=np.random.default_rng([s[4],s[1],int(s[2]*100),(list(SEV)+['shift']).index(s[3]),sum(map(ord,s[0]))])
        if s[3]=='shift':   # low noise, high noise from 400 to 800 s, then low again
            nz[:,b]=noise('low',N,rng); nz[400:800,b]=noise('high',N,rng)[400:800]
        else: nz[:,b]=noise(s[3],N,rng)
       """)
sub("    th_=np.broadcast_to(theta,(B,theta.shape[-1]))\n","""    th_=np.broadcast_to(theta,(B,theta.shape[-1]))
    qs=np.ones(B); low=np.zeros(B,bool); tl=np.zeros(B); tu=np.zeros(B)
""")
sub("        mo=m; Qo=Qc\n","""        if qmap is not None:
            kind,a_=qmap; a_=np.broadcast_to(a_,(B,a_.shape[-1]))
            if kind=='filter':     # tau_down, tau_up
                qs=qs+(q-qs)/np.where(q<qs,a_[:,0],a_[:,1])
            elif kind=='hyst':     # lo, hi, t_down, t_up, ramp
                tl=np.where(q<a_[:,0],tl+1,0); tu=np.where(q>a_[:,1],tu+1,0)
                low=np.where(tl>=a_[:,2],True,np.where(tu>=a_[:,3],False,low))
                qs=qs+np.clip((~low).astype(float)-qs,-1/a_[:,4],1/a_[:,4])
            else: qs=a_[:,0]+0*q   # constant
            q=qs
        mo=m; Qo=Qc
""")
sub("        Iapp=cmd\n","""        Iapp=cmd
        if trace is not None: trace.append((q.copy(),m.copy(),100*np.abs(zh-z)))
""")
open('sim2.py','w').write(s)
