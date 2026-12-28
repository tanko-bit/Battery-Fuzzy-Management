# Ageing factors (KIT cells) used in final.py: capacity 0.8 -> R x1.2 ; capacity 0.7 -> R x1.47
import pandas as pd
x=pd.read_csv('ageing_repo/results/stage6/aged_drive_errors.csv').drop_duplicates(['cell_id','latest_checkup'])
x['soh']=x.true_capacity_ah/x.new_capacity_ah
for lo,hi in [(.78,.82),(.68,.73)]:
    k=x[(x.soh>lo)&(x.soh<hi)]; print(len(k),k.soh.median(),k.r0_factor.median())
