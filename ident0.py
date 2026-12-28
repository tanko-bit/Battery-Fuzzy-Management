import common; common.TEMPS[0]='0degC'
src=open('ident.py').read().replace("for T in TEMPS:","for T in [0]:").replace("json.dump(params,open('params.json','w'))","P=json.load(open('params.json')); P['0']=params[0]; json.dump(P,open('params.json','w'))").replace("r.to_csv('valid.csv',index=False)","r.to_csv('valid0.csv',index=False)")
exec(src)
