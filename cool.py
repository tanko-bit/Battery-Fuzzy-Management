from sim3 import *
th_={k:np.array(v) for k,v in json.load(open('theta.json')).items()}; F=json.load(open('frozen.json')); qm=(F['selected'],np.array(F['params']))
pk=profs(['US06']); HS=[1,.7,.5,.5,.7,1]; res=[]
for health,c_,rr in [('new',1,1),('80% SOH',.8,1.2),('70% SOH',.7,1.47)]:
    sc=[('US06',2,.8,'medium',s*10+c,45,3.0) for s in range(20) for c in range(6)]
    for lab,kw in [('Thermal cut-off on',{}),('No thermal cut-off',{'Tbias':-100})]:
        d=run('RA',sc,th_['RA'],pk,group=6,hs=np.tile(HS,20),rs=rr,qs_=c_,safety='new',margin=.05,qmap=qm,nocool=True,**kw)
        g=d.groupby(np.arange(len(d))//6).agg(peakT=('peakT','max'),vt=('vt','max'),vv=('vv','max'),unmet=('unmet','sum'))
        res.append(g.assign(health=health,case=lab))
k=pd.concat(res); k.to_csv('cool.csv',index=False); print(k.groupby(['health','case'],sort=False).mean().round(2))
