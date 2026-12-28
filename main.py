from sim import *
train=profs(['Mixed1','Mixed2','Mixed3']); test=profs(['UDDS','US06'])
names=['Mixed1','Mixed2']; assert all((n,T) in train for n in names for T in Tt)
trsc=[(n,i,z,s,1000) for n in names for i in range(3) for z in (.2,.5,.8) for s in SEV]
bounds={'PID':[(0,.05),(0,5),(0,.02),(0,.3),(1,30)],
        'F':[(.02,.2),(5,20),(0,.3),(0,.8),(.2,1),(.05,.4)]}
def cost(d): return d.Eerr/2+d.soc_ctl+d.hot/2+d.tvm/10+d.cool/.5
C={'PID':'PID','T1':'T1','IT2':'IT2','RA':'RA'}; best={}; NC=80
for c in C:
    b=np.array(bounds['PID' if c=='PID' else 'F'],float)
    cand=np.random.default_rng(7).uniform(b[:,0],b[:,1],(NC,len(b)))
    J=[]
    for i in range(0,NC,20):
        k=cand[i:i+20]; sc=trsc*len(k); th_=np.repeat(k,len(trsc),0)
        d=run(c,sc,th_,train); J+=list(cost(d).values.reshape(len(k),-1).mean(1))
    best[c]=cand[int(np.argmin(J))]; print(c,np.round(best[c],4),min(J),flush=True)
json.dump({k:v.tolist() for k,v in best.items()},open('theta.json','w'))
tsc=[(n,i,z,s,seed) for n in ['UDDS','US06'] for i in range(3) for z in (.2,.5,.8) for s in SEV for seed in range(20)]
res=[]
for c in C:
    d=run(c,tsc,best[c],test)
    meta=pd.DataFrame(tsc,columns=['profile','ti','z0','sev','seed']); res.append(pd.concat([meta,d],axis=1).assign(ctrl=c)); print(c,'done',flush=True)
pd.concat(res).to_csv('closed.csv',index=False)
