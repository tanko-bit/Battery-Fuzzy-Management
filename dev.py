from sim2 import *
th_={k:np.array(v) for k,v in json.load(open('theta.json')).items()}
train=profs(['Mixed1','Mixed2']); SV=['low','medium','high','shift']
design=[(n,i,z,s,2000) for n in ['Mixed1','Mixed2'] for i in range(3) for z in (.2,.5,.8) for s in SV]
# diagnosis: D with live q versus q held at its run mean
tr=[]; d=run('RA',design,th_['RA'],train,trace=tr)
q=np.stack([t[0] for t in tr]); err=np.stack([t[2] for t in tr])
c=run('RA',design,th_['RA'],train,qmap=('const',q.mean(0)[:,None]))
sev=np.array([x[3] for x in design])
for s in SV:
    k=sev==s; print(s,'mean q %.3f sd q %.3f  TV live %.2f  TV constant q %.2f'%(q[:,k].mean(),q[:,k].std(0).mean(),d.tvm[k].mean(),c.tvm[k].mean()))
print('shift scenario mean q by period', [round(float(q[a:b][:,sev=='shift'].mean()),3) for a,b in [(100,400),(400,800),(800,1200)]])
print('corr q vs SOC abs error', round(float(np.corrcoef(q.ravel(),err.ravel())[0,1]),3))
def cost(d): return d.Eerr/2+d.soc_ctl+d.hot/2+d.tvm/10+d.cool/.5
rng=np.random.default_rng(11); NC=80; best={}
for kind,b in [('filter',[(5,20),(30,120)]),('hyst',[(.2,.5),(.6,.85),(2,10),(10,60),(5,20)])]:
    b=np.array(b,float); cand=rng.uniform(b[:,0],b[:,1],(NC,len(b))); J=[]
    for i in range(0,NC,10):
        k=cand[i:i+10]; r=run('RA',design*len(k),th_['RA'],train,qmap=(kind,np.repeat(k,len(design),0)))
        J+=list(cost(r).values.reshape(len(k),-1).mean(1))
    best[kind]=cand[int(np.argmin(J))]; print(kind,'best',np.round(best[kind],3),round(min(J),4),flush=True)
# selection on separate validation cycles
val=profs(['Mixed%d'%i for i in range(3,9)])
keys=[('Mixed3',1),('Mixed3',2)]+[('Mixed%d'%n,i) for n in range(4,9) for i in (0,1)]
vsc=[(n,i,z,s,3000) for n,i in keys for z in (.2,.5,.8) for s in SV]
sv=np.array([x[3] for x in vsc]); J={}
for lab,a,kw in [('old D','RA',{}),('C','IT2',{})]+[(k,'RA',{'qmap':(k,v)}) for k,v in best.items()]:
    r=run(a,vsc,th_[a],val,**kw); J[lab]=cost(r).mean()
    print('VAL',lab,round(J[lab],4),r[['soc_ctl','Eerr','tvm']].mean().round(3).to_dict(),'high TV',round(r.tvm[sv=='high'].mean(),2))
sel=min(best,key=J.get)
json.dump({'selected':sel,'params':best[sel].tolist(),'all':{k:v.tolist() for k,v in best.items()},
  'criteria':'high severity: TV <= 50% of old D; SOC tracking <= C + 0.02 pp; energy error <= C + 0.2 pp'},open('frozen.json','w'))
print('SELECTED',sel)
