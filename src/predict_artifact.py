"""CSV inference interface for later UI integration; no fitting or adaptation here."""
import argparse
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from reliability_core import FEATURES

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--artifact',required=True)
    parser.add_argument('--input',required=True)
    parser.add_argument('--output',required=True)
    a=parser.parse_args()
    model=joblib.load(a.artifact)
    data=pd.read_csv(a.input)
    missing=set(FEATURES)-set(data.columns)
    if missing:raise ValueError(f'Missing original metrics: {sorted(missing)}')
    x=data[FEATURES]
    phi,base=model.explain(x,model.background)
    result=data[[c for c in ['project','version','class_name'] if c in data]].copy()
    if 'class_name' not in result and 'name.1' in data: result['class_name']=data['name.1']
    if 'project' not in result and 'name' in data: result['project']=data['name'].astype(str).str.strip().str.lower()
    result['risk_score']=model.scores(x);result['predicted_class']=(result.risk_score>=.5).astype(int)
    result['base_log_odds']=base
    result['outside_source_range']=((x.to_numpy()<model.source_min)|(x.to_numpy()>model.source_max)).any(1)
    for j,f in enumerate(FEATURES):result['shap_'+f]=phi[:,j]
    result['top_3_metrics']=[';'.join(FEATURES[j] for j in np.argsort(-abs(v),kind='stable')[:3]) for v in phi]
    destination=Path(a.output);destination.parent.mkdir(parents=True,exist_ok=True)
    result.to_csv(destination,index=False)
    print(f'Saved {len(result)} predictions to {destination}')
    print('Scores are uncalibrated model outputs. Per-instance retraining stability requires a separate experiment.')

if __name__=='__main__':main()
