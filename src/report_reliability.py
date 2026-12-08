"""Graphs, reproduction checks and presentation tables from completed experiments."""
import argparse, json, time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from reliability_core import FEATURES, METHODS
ROOT=Path(__file__).resolve().parents[1]
LABELS={'logistic':'No adaptation','coral_mean_logistic':'CORAL + mean','linear_tca_logistic':'Linear TCA'}
COLORS=['#2563eb','#d97706','#059669']
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':120})

def main(mode,run_name=None):
    out=ROOT/'reports/reliability'/(run_name or mode);figs=out/'figures'
    r=pd.read_csv(out/'outer_results.csv');st=pd.read_csv(out/'stability_results.csv');sel=pd.read_csv(out/'selector_results.csv')
    data=pd.read_csv(ROOT/'data/processed/combined_defect_data.csv')
    projects=list(r.project.unique())
    (out/'selection_manifest.json').write_text(json.dumps([{'target_project':z.project,'selector':z.selector,'method':z.method,'artifact':f'artifacts/{z.project}_{z.method}.joblib'} for z in sel.itertuples()],indent=2))
    (out/'feature_schema.json').write_text(json.dumps({'ordered_features':FEATURES,'input_unit':'Java class','feature_type':'numeric finite','prediction_threshold':.5,'explanation_scale':'log_odds','score_calibrated':False},indent=2))
    valid=[]
    for project in projects:
        for method in METHODS:
            checkpoint=joblib.load(out/'checkpoints'/f'{project}_outer__{method}.joblib')
            for factor,table in checkpoint['stats'].items():
                for metric in table:
                    valid.append(dict(project=project,method=method,factor=factor,metric=metric,valid_instances=int(table[metric].notna().sum()),total_instances=len(table)))
    pd.DataFrame(valid).to_csv(out/'stability_valid_counts.csv',index=False)
    def save(fig,name):
        fig.savefig(figs/f'{name}.png',bbox_inches='tight');fig.savefig(figs/f'{name}.pdf',bbox_inches='tight');plt.close(fig)
    for metric,title,filename in [('average_precision','Average precision (higher is better)','01_predictive_performance'),('training_jaccard_5','Retraining stability: top-5 Jaccard','02_training_stability')]:
        fig,ax=plt.subplots(figsize=(10,5));x=np.arange(len(projects));w=.24
        for i,m in enumerate(METHODS):
            vals=r[r.method==m].set_index('project').loc[projects,metric]
            ax.bar(x+(i-1)*w,vals,w,label=LABELS[m],color=COLORS[i])
        ax.set_xticks(x,projects);ax.set_ylim(0,1);ax.set_ylabel(title);ax.legend();ax.set_title('Held-out project evaluation' + (' — SMOKE ONLY' if mode=='smoke' else ''));save(fig,filename)
    fig,axes=plt.subplots(1,3,figsize=(15,4),sharey=True)
    for ax,factor in zip(axes,['training','background','source_sensitivity']):
        table=st[st.factor==factor]
        for i,m in enumerate(METHODS):
            ax.plot(projects,table[table.method==m].set_index('project').loc[projects,'jaccard_5'],marker='o',label=LABELS[m],color=COLORS[i])
        ax.set_title(factor.replace('_',' ').title());ax.set_ylim(0,1)
    axes[0].set_ylabel('Mean top-5 Jaccard');axes[-1].legend();fig.suptitle('Separate sources of explanation variation');fig.tight_layout();save(fig,'03_stability_factors')
    fig,ax=plt.subplots(figsize=(9,6))
    for i,m in enumerate(METHODS):
        z=r[r.method==m];ax.scatter(z.average_precision,z.training_jaccard_5,label=LABELS[m],color=COLORS[i],s=65)
        for row in z.itertuples():ax.annotate(row.project,(row.average_precision,row.training_jaccard_5),xytext=(4,4),textcoords='offset points',fontsize=9)
    ax.set_xlabel('Average precision');ax.set_ylabel('Retraining top-5 Jaccard');ax.legend();ax.set_title('Predictive performance and explanation stability');save(fig,'04_tradeoff')
    fig,axes=plt.subplots(1,2,figsize=(12,5))
    for ax,metric,label in zip(axes,['average_precision','training_jaccard_5'],['Average precision','Retraining top-5 Jaccard']):
        for name,c in [('performance_only','#2563eb'),('reliability_aware','#d97706')]:
            z=sel[sel.selector==name].set_index('project').loc[projects]
            ax.plot(projects,z[metric],marker='o',label=name.replace('_',' '),color=c)
        ax.set_ylabel(label);ax.set_ylim(0,1)
    axes[0].legend();fig.suptitle('Selections made using inner source-project validation only');fig.tight_layout();save(fig,'05_selector_comparison')
    curve=pd.read_csv(out/'inspection_curves.csv')
    fig,axes=plt.subplots(2,2,figsize=(11,8),squeeze=False)
    for ax,p in zip(axes.flat,projects):
        for i,m in enumerate(METHODS):
            z=curve[(curve.project==p)&(curve.method==m)]
            ax.plot(z.budget_fraction,z.recall_loc,label=LABELS[m],color=COLORS[i])
        ax.axvline(.2,color='gray',linestyle='--');ax.set_title(p);ax.set_xlabel('Fraction of recorded LOC budget');ax.set_ylabel('Defective-class recall');ax.set_ylim(0,1.02)
    for ax in list(axes.flat)[len(projects):]:ax.set_visible(False)
    axes[0,0].legend(fontsize=9);fig.suptitle('Whole-class inspection; zero-LOC classes included at no cost');fig.tight_layout();save(fig,'06_loc_budget_curves')
    curve[np.isclose(curve.budget_fraction,.2)].to_csv(out/'loc20_results.csv',index=False)
    # Fixed example: first label-independently sampled Ant instance, TCA.
    p=projects[0];m='linear_tca_logistic';cached=joblib.load(out/'checkpoints'/f'{p}_outer__{m}.joblib')
    target=data[data.project==p].reset_index(drop=True);ix=int(cached['target_indices'][0]);phi=cached['phi'][ix]
    order=np.argsort(np.abs(phi))[-10:];repeated=cached['training_phi'][:,0,:]
    fig,axes=plt.subplots(1,2,figsize=(14,6))
    axes[0].barh(np.array(FEATURES)[order],phi[order],color=['#dc2626' if v>0 else '#2563eb' for v in phi[order]])
    axes[0].axvline(0,color='gray');axes[0].set_xlabel('Original-metric SHAP contribution (log-odds)');axes[0].set_title(f'Linear TCA score={cached["scores"][ix]:.3f}; recorded label={target.defective.iloc[ix]}')
    axes[1].boxplot([repeated[:,j] for j in order],vert=False,tick_labels=np.array(FEATURES)[order],showfliers=True)
    axes[1].axvline(0,color='gray');axes[1].set_xlabel('SHAP contribution under source bootstraps');axes[1].set_title('Same class and fixed background; varying source samples')
    fig.suptitle(str(target.class_name.iloc[ix]),fontsize=10);fig.tight_layout();save(fig,'07_tca_local_and_variation')
    pd.DataFrame({'feature':FEATURES,'original_value':target.loc[ix,FEATURES].to_numpy(),'shap_log_odds':phi,'bootstrap_mean':repeated.mean(0),'bootstrap_std':repeated.std(0)}).to_csv(out/'local_example.csv',index=False)
    # Reproduce existing published outputs without changing them.
    checks=[];cost=[]
    mappings={'logistic':'baseline_predictions.csv','coral_mean_logistic':'adaptation_predictions.csv','linear_tca_logistic':'tca_predictions.csv'}
    for p in projects:
        target=data[data.project==p];source=data[data.project!=p]
        for m in METHODS:
            model=joblib.load(out/'artifacts'/f'{p}_{m}.joblib')
            old=pd.read_csv(ROOT/'reports'/mappings[m]);old=old[(old.project==p)&(old.model==m)]
            merged=pd.DataFrame({'class_name':target.class_name,'new':model.scores(target[FEATURES])}).merge(old[['class_name','risk_score']],on='class_name',validate='one_to_one')
            error=float(np.max(np.abs(merged.new-merged.risk_score)))
            if error>1e-6:raise AssertionError(f'Original prediction mismatch: {p}/{m}: {error}')
            row=dict(project=p,method=m,max_original_score_error=error)
            original=ROOT/'reports/explanations'/f'{p}_{m}_explanations.csv'
            if original.exists():
                oldx=pd.read_csv(original).set_index('class_name').loc[target.class_name]
                ph,_=model.explain(target[FEATURES],source[FEATURES])
                row['max_original_full_background_shap_error']=float(np.abs(ph-oldx[['shap_'+f for f in FEATURES]].to_numpy()).max())
                if row['max_original_full_background_shap_error']>1e-5:raise AssertionError(row)
            checks.append(row)
            timings=[]
            for _ in range(20):
                tick=time.perf_counter();model.explain(target[FEATURES],model.background);timings.append(time.perf_counter()-tick)
            cost.append(dict(project=p,method=m,classes=len(target),explanation_seconds_median=np.median(timings),background_size=len(model.background),algorithm='exact_affine_including_additivity_check'))
    pd.DataFrame(checks).to_csv(out/'original_reproduction_checks.csv',index=False)
    pd.DataFrame(cost).to_csv(out/'explanation_cost.csv',index=False)
    print('Figures, original prediction checks, explanation checks and cost measurements complete.')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['smoke','full'],default='full');p.add_argument('--run-name');a=p.parse_args();main(a.mode,a.run_name)
