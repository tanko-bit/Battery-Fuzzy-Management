from faults import *
from dev3 import *
from scipy.stats import norm
th_={k:np.array(v) for k,v in json.load(open('theta.json')).items()}; F=json.load(open('frozen.json')); qm=(F['selected'],np.array(F['params']))
train=profs(['Mixed1','Mixed2'])
sc=[('Mixed%d'%n,i,z,s,5000+k) for n in (1,2) for i in range(3) for z in (.2,.3) for s in ('medium','high') for k in range(3)]
for m in [0,.05,.1,.15,.2]:
    d=run('RA',[(*x,55,2.0) for x in sc],th_['RA'],train,qmap=qm,safety='new',margin=m); print('margin',m,int((d.vv>0).sum()),int(d.vv.sum()),round(d.unmet.mean(),4))
d=run('RA',[(*x,55,2.0) for x in sc],th_['RA'],train,qmap=qm); print('old',int((d.vv>0).sum()),len(sc),int(d.vv.sum()),round(d.unmet.mean(),4))
p=confidence([('Mixed1',0),('Mixed1',1),('Mixed2',2)],train,range(6000,6008),th_,qm)
a=p.groupby(['seed','ctrl']).soc_ctl.mean().unstack(); z=a.D-a.C
delta=0.1*a.C.mean(); n=((norm.ppf(.975)+norm.ppf(.8))*z.std()/delta)**2
print('pilot C %.3f D %.3f diff sd %.4f margin %.4f n %.1f'%(a.C.mean(),a.D.mean(),z.std(),delta,n))
