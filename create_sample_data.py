import pandas as pd
import numpy as np

weapons = pd.DataFrame({
    'weapon_id': ['W1', 'W2', 'W3'],
    'range_km': [100,150,120],
    'speed': [900,1200,1100],
    'accuracy': [0.85,0.9,0.8],
    'ammo': [1,2,1]
})

targets = pd.DataFrame({
    'target_id': ['T1','T2','T3'],
    'armor':[0.8,0.4,0.6],
    'size':[2.5,1.2,1.8],
    'mobility':[0.3,0.7,0.5],
    'value':[100,80,90]
})

pairs = []
for _, w in weapons.iterrows():
    for _, t in targets.iterrows():
        kill_prob = np.clip(0.5+0.2*(w['accuracy']-t['armor']),0,1)
        pairs.append({'range_km':w['range_km'],'speed':w['speed'],'accuracy':w['accuracy'],
                      'armor':t['armor'],'size':t['size'],'mobility':t['mobility'],'kill_prob':kill_prob})

df_pairs = pd.DataFrame(pairs)
weapons.to_csv("weapons.csv",index=False)
targets.to_csv("targets.csv",index=False)
df_pairs.to_csv("kill_training_data.csv",index=False)
print("Sample CSVs created")
