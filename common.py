import numpy as np, pandas as pd, os, json
from scipy.signal import lfilter
D=os.environ.get('LG_DATA','data_repo/data'); TEMPS={10:'10degC',25:'25degC',40:'40degC'}; QN=2.78*3600
def cyc(T,name):
    p=f'{D}/cycles/{TEMPS[T]}/{name}.csv'
    if not os.path.exists(p): return None
    idx=pd.read_csv(D+'/cycles_index.csv')
    m=idx[(idx.temp==TEMPS[T])&(idx.cycle==name)]
    if len(m)==0 or not bool(m.valid.iloc[0]): return None
    d=pd.read_csv(p); d['I']=-d['I']; return d   # positive = discharge
def ocvtab(T):
    d=pd.read_csv(f'{D}/ocv/{TEMPS[T]}.csv'); return d
