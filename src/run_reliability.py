"""Reproducible nested project validation. Run --mode smoke before --mode full."""
import argparse, hashlib, itertools, json, platform, time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import sklearn, scipy
from threadpoolctl import threadpool_limits
from reliability_core import FEATURES, METHODS, FrozenPipeline, performance, stability, select, budget_curve

ROOT = Path(__file__).resolve().parents[1]

def seed_for(text, seed):
    return (int(hashlib.sha256(text.encode()).hexdigest()[:8],16)+seed) % (2**32)

def sample_indices(n,size,rng):
    return np.sort(rng.choice(n,min(n,size),replace=False))

def fold(source,target,method,tag,cfg,out,diagnostics):
    start=time.perf_counter()
    cache=out/'checkpoints'/f'{tag}__{method}.joblib'
    if cache.exists():
        return joblib.load(cache)
    seed=seed_for(tag,cfg['seed']) # same samples across candidates
    rng=np.random.default_rng(seed)
    x=source[FEATURES].to_numpy(); t=target[FEATURES].to_numpy()
    labels=source.defective.to_numpy()
    model=FrozenPipeline().fit(x,labels,t,method)
    bg_idx=sample_indices(len(x),cfg['background_size'],rng)
    target_idx=sample_indices(len(t),cfg['target_sample'],rng)
    bg=x[bg_idx]; tx=t[target_idx]
    phi,base=model.explain(t,bg)
    training_phi=[];training_scores=[]; background_phi=[];background_scores=[]
    groups=[np.flatnonzero(source.project.to_numpy()==p) for p in sorted(source.project.unique())]
    fit_seconds=0.0
    for r in range(cfg['repeats']):
        rr=np.random.default_rng(seed_for(f'{tag}/bootstrap/{r}',cfg['seed']))
        ix=np.concatenate([rr.choice(g,len(g),replace=True) for g in groups])
        tick=time.perf_counter()
        boot=FrozenPipeline().fit(x[ix],labels[ix],t,method)
        fit_seconds+=time.perf_counter()-tick
        training_phi.append(boot.explain(tx,bg)[0]);training_scores.append(boot.scores(tx))
        if diagnostics:
            br=np.random.default_rng(seed_for(f'{tag}/background/{r}',cfg['seed']))
            background_phi.append(model.explain(tx,x[sample_indices(len(x),cfg['background_size'],br)])[0])
            background_scores.append(model.scores(tx))
    stats={'training':stability(training_phi,training_scores,cfg['ks'])}
    if diagnostics:
        stats['background']=stability(background_phi,background_scores,cfg['ks'])
        sp=[];ss=[]
        for project in sorted(source.project.unique()):
            keep=source.project.to_numpy()!=project
            sub=FrozenPipeline().fit(x[keep],labels[keep],t,method)
            sp.append(sub.explain(tx,bg)[0]);ss.append(sub.scores(tx))
        stats['source_sensitivity']=stability(sp,ss,cfg['ks'])
    scores=model.scores(t)
    model.background=bg
    model.metadata=dict(features=FEATURES,source_projects=sorted(source.project.unique()),
                        target_project=str(target.project.iloc[0]),config=cfg,reference_indices=bg_idx.tolist(),
                        explanation_scale='log_odds',explanation='exact_interventional_affine',seed=seed)
    result=dict(model=model,performance=performance(target.defective,scores),stats=stats,
                scores=scores,phi=phi,base=base,target_indices=target_idx,training_phi=np.asarray(training_phi),
                runtime_seconds=time.perf_counter()-start,bootstrap_fit_seconds=fit_seconds)
    joblib.dump(result,cache)
    return result

def run(args):
    cfg=dict(mode=args.mode,seed=args.seed,repeats=args.repeats or (3 if args.mode=='smoke' else 8),
             target_sample=args.target_sample or (12 if args.mode=='smoke' else 64),background_size=args.background_size,
             tolerance=args.tolerance,ks=sorted(set([3,5]+args.ks+[args.primary_k])),primary_k=args.primary_k,threshold=.5)
    if min(cfg['ks'])<1 or max(cfg['ks'])>len(FEATURES): raise ValueError('k must be between 1 and 20.')
    if cfg['background_size']<2 or cfg['target_sample']<1: raise ValueError('Invalid sample sizes.')
    if cfg['repeats']<2: raise ValueError('At least two repetitions required.')
    path=ROOT/'data/processed/combined_defect_data.csv'
    data=pd.read_csv(path)
    assert not data[FEATURES].isna().any().any()
    assert np.isfinite(data[FEATURES]).all().all()
    cfg['data_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
    cfg['code_sha256']=hashlib.sha256(b''.join((ROOT/'src'/f).read_bytes() for f in ['reliability_core.py','run_reliability.py','domain_adaptation.py','tca.py'])).hexdigest()
    out=ROOT/'reports'/'reliability'/(args.run_name or args.mode)
    out.mkdir(parents=True,exist_ok=True)
    config_path=out/'config.json'
    if config_path.exists() and json.loads(config_path.read_text())!=cfg:
        raise ValueError('Configuration/code changed. Archive or remove this mode output before rerunning.')
    config_path.write_text(json.dumps(cfg,indent=2))
    for name in ['checkpoints','artifacts','figures']: (out/name).mkdir(exist_ok=True)
    versions=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__,joblib=joblib.__version__)
    (out/'versions.json').write_text(json.dumps(versions,indent=2))
    projects=sorted(data.project.unique()); outer_projects=projects[:1] if args.mode=='smoke' else projects
    results=[];inners=[];selectors=[];stabilities=[];instances=[];curves=[];checks=[]
    for target_name in outer_projects:
        source=data[data.project!=target_name].reset_index(drop=True)
        target=data[data.project==target_name].reset_index(drop=True)
        inner=[]
        for pseudo in sorted(source.project.unique()):
            a=source[source.project!=pseudo].reset_index(drop=True)
            b=source[source.project==pseudo].reset_index(drop=True)
            for method in METHODS:
                r=fold(a,b,method,f'{target_name}_inner_{pseudo}',cfg,out,False)
                row=dict(outer_project=target_name,pseudo_target=pseudo,method=method,**r['performance'],**r['stats']['training'].mean().to_dict())
                inner.append(row);inners.append(row)
        # This decision receives ONLY inner rows; outer scores/explanations do not yet exist.
        perf,reliable,means=select(pd.DataFrame(inner),cfg['tolerance'],cfg['primary_k'])
        print(f'{target_name}: performance-only={perf}; reliability-aware={reliable}',flush=True)
        for method in METHODS:
            r=fold(source,target,method,f'{target_name}_outer',cfg,out,True)
            model=r['model']; artifact=out/'artifacts'/f'{target_name}_{method}.joblib'
            joblib.dump(model,artifact)
            restored=joblib.load(artifact)
            np.testing.assert_allclose(restored.scores(target[FEATURES]),r['scores'],atol=1e-12)
            np.testing.assert_allclose(restored.explain(target[FEATURES],restored.background)[0],r['phi'],atol=1e-12)
            checks.append(dict(project=target_name,method=method,reload_pass=True,
                               max_additivity_error=float(np.max(np.abs(r['base']+r['phi'].sum(1)-model.log_odds(target[FEATURES]))))))
            row=dict(project=target_name,method=method,**r['performance'],runtime_seconds=r['runtime_seconds'],bootstrap_fit_seconds=r['bootstrap_fit_seconds'])
            row.update({f'training_{k}':v for k,v in r['stats']['training'].mean().items()})
            results.append(row)
            for label,chosen in [('performance_only',perf),('reliability_aware',reliable)]:
                if chosen==method: selectors.append(dict(selector=label,**row))
            for factor,frame in r['stats'].items():
                stabilities.append(dict(project=target_name,method=method,factor=factor,instances=len(frame),**frame.mean().to_dict()))
            frame=target[['project','class_name','defective','loc']].copy()
            frame['method']=method;frame['risk_score']=r['scores'];frame['predicted_class']=(r['scores']>=.5).astype(int)
            frame['base_log_odds']=r['base'];frame['stability_measured']=False
            frame['outside_source_range']=((target[FEATURES].to_numpy()<model.source_min)|(target[FEATURES].to_numpy()>model.source_max)).any(1)
            for j,f in enumerate(FEATURES): frame['shap_'+f]=r['phi'][:,j]
            frame['top_3_metrics']=[';'.join(FEATURES[j] for j in np.argsort(-np.abs(p),kind='stable')[:3]) for p in r['phi']]
            for col in r['stats']['training']:
                frame['training_'+col]=np.nan
                frame.loc[r['target_indices'],'training_'+col]=r['stats']['training'][col].to_numpy()
            frame.loc[r['target_indices'],'stability_measured']=True
            instances.append(frame)
            for b in budget_curve(target.defective,r['scores'],target['loc'],target.class_name,np.linspace(0,1,21)):
                curves.append(dict(project=target_name,method=method,**b))
            print(f'  {method}: AP={row["average_precision"]:.4f}, J5={row["training_jaccard_5"]:.4f}',flush=True)
    tables=dict(outer_results=pd.DataFrame(results),inner_results=pd.DataFrame(inners),selector_results=pd.DataFrame(selectors),stability_results=pd.DataFrame(stabilities),instance_results=pd.concat(instances,ignore_index=True),inspection_curves=pd.DataFrame(curves),verification=pd.DataFrame(checks))
    for name,table in tables.items(): table.to_csv(out/f'{name}.csv',index=False)
    tables['outer_results'].groupby('method').mean(numeric_only=True).to_csv(out/'macro_results.csv')
    tables['selector_results'].groupby('selector').mean(numeric_only=True).to_csv(out/'selector_macro.csv')
    s=tables['selector_results']; metrics=['average_precision','roc_auc','f1','mcc',f'training_jaccard_{cfg["primary_k"]}']
    dif=s[s.selector=='reliability_aware'].set_index('project')[metrics]-s[s.selector=='performance_only'].set_index('project')[metrics]
    dif.to_csv(out/'paired_selector_differences.csv')
    # Project-unit exploratory bootstrap, never seeds treated as independent projects.
    rng=np.random.default_rng(4321); draws=dif.to_numpy()[rng.integers(0,len(dif),(10000,len(dif)))].mean(1)
    pd.DataFrame({'metric':metrics,'mean_difference':dif.mean().values,'exploratory_2.5pct':np.quantile(draws,.025,axis=0),'exploratory_97.5pct':np.quantile(draws,.975,axis=0)}).to_csv(out/'paired_exploratory_intervals.csv',index=False)
    print(f'Completed: {out}',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--mode',choices=['smoke','full'],default='smoke');parser.add_argument('--repeats',type=int);parser.add_argument('--tolerance',type=float,default=.02)
    parser.add_argument('--ks',type=int,nargs='+',default=[3,5]);parser.add_argument('--primary-k',type=int,default=5)
    parser.add_argument('--target-sample',type=int);parser.add_argument('--background-size',type=int,default=64);parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--run-name',help='Separate output folder for a predeclared sensitivity run')
    with threadpool_limits(limits=1): run(parser.parse_args())
