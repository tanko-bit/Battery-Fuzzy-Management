import common; common.TEMPS.update({-10:'n10degC',-20:'n20degC'})
src=open('ident.py').read().replace("for T in TEMPS:","for T in [-10,-20]:").replace("json.dump(params,open('params.json','w'))","P=json.load(open('params.json')); P.update({str(k):v for k,v in params.items()}); json.dump(P,open('params.json','w'))").replace("r.to_csv('valid.csv',index=False)","r.to_csv('validc.csv',index=False)")
exec(src)
