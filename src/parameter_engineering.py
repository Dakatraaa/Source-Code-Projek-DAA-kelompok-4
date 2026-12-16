"""Pembentukan parameter: estimasi permintaan kronologis, biaya simulasi, anggaran, dan estimasi kapasitas."""
import argparse, csv, hashlib, json, math, platform, sys
from collections import defaultdict
from decimal import Decimal, ROUND_HALF_UP, localcontext
from fractions import Fraction
from pathlib import Path
import numpy as np
import pandas as pd

D = Decimal
METHODS = ('historical_mean', 'ma4', 'ma8')

def half_up(value, places=0):
    return value.quantize(D(1).scaleb(-places), rounding=ROUND_HALF_UP)

def spd(value):
    return str(D(value).scaleb(-2).quantize(D('0.01')))

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def load_panel(path, cfg):
    frame = pd.read_csv(path, dtype=str)
    assert list(frame.shape) == cfg['data']['expected_processed_shape']
    assert not frame.duplicated(['week','sku']).any()
    weeks = sorted(frame.week.unique())
    skus = sorted(map(int, frame.sku.unique()))
    assert len(weeks) == 98 and len(skus) == 44
    assert all(x.days == 7 for x in pd.to_datetime(weeks).to_series().diff().dropna())
    panel = {s: [] for s in skus}
    for row in frame.sort_values('week').itertuples(index=False):
        q, p = D(row.weekly_sales), D(row.price)
        assert q.is_finite() and p.is_finite() and q >= 0 and q == int(q) and p > 0
        panel[int(row.sku)].append((row.week, int(q), p))
    assert all([r[0] for r in rows] == weeks for rows in panel.values())
    assert weeks[77] == cfg['temporal_split']['development']['end'] and weeks[78] == cfg['temporal_split']['testing']['start']
    return weeks, skus, panel

def estimate(history, method):
    assert len(history) >= 8
    window = history if method == 'historical_mean' else history[-int(method[2:]):]
    with localcontext() as ctx:
        ctx.prec = 40
        q = int(half_up(D(sum(r[1] for r in window))/len(window)))
        p = int(half_up(sum((r[2] for r in history[-4:]), D(0))/4, 2)*100)
    return q, p

def predictions(panel, weeks, skus, indices, methods):
    rows = []
    for t in indices:
        for s in skus:
            hist = panel[s][:t-1]
            assert hist[-1][0] < weeks[t-1]
            for method in methods:
                q,p = estimate(hist, method)
                rows.append(dict(week_index=t, decision_week=weeks[t-1], sku=s, method=method,
                    history_end=hist[-1][0], history_count=len(hist), demand_estimate=q,
                    selling_price_integer=p, selling_price_estimate=spd(p)))
    return pd.DataFrame(rows)

def evaluation(pred, panel):
    ev = pred[['week_index','decision_week','sku','method','demand_estimate']].copy()
    ev['actual_weekly_sales'] = [panel[s][t-1][1] for t,s in zip(ev.week_index,ev.sku)]
    ev['absolute_error'] = (ev.actual_weekly_sales-ev.demand_estimate).abs()
    return ev

def metrics(ev, groups):
    out = ev.groupby(groups,sort=False).agg(n=('absolute_error','size'),sum_absolute_error=('absolute_error','sum'),actual_units=('actual_weekly_sales','sum')).reset_index()
    out['MAE'] = out.sum_absolute_error/out.n
    out['WAPE_percent'] = 100*out.sum_absolute_error/out.actual_units.replace(0,np.nan)
    return out

def mappings(skus,cfg):
    rows=[]
    for sc in cfg['cost']['scenarios']:
        for seed in sc['seeds']:
            sid=sc['id'] if seed is None else f"{sc['id']}_{seed}"
            values=[sc['percent']]*len(skus) if seed is None else np.random.Generator(np.random.PCG64(seed)).integers(sc['min_percent'],sc['max_percent']+1,size=len(skus))
            for sku,a in zip(skus,values):
                rows.append(dict(scenario_id=sid,cost_scenario=sc['id'],random_seed=seed,sku=sku,procurement_cost_percent=int(a)))
    df=pd.DataFrame(rows); df['random_seed']=df.random_seed.astype('Int64')
    return df

def package(q,p,a):
    revenue=q*p
    cost=int(half_up(D(revenue)*a/100))
    return revenue,cost,revenue-cost

def exact_median(values):
    v=sorted(map(int,values)); n=len(v)
    return Fraction(v[(n-1)//2]+v[n//2],2)

def build_packages(pred, mapping):
    df=pred.merge(mapping,on='sku',validate='many_to_many')
    df['split']=np.where(df.week_index<=78,'development','testing')
    vals=[package(int(q),int(p),int(a)) for q,p,a in zip(df.demand_estimate,df.selling_price_integer,df.procurement_cost_percent)]
    df[['revenue_integer','cost_integer','profit_integer']]=pd.DataFrame(vals,index=df.index)
    for x in ['revenue','cost','profit']:
        df['estimated_package_'+x]=df[x+'_integer'].map(spd)
    df['procurement_cost_ratio']=df.procurement_cost_percent/100
    df['economic_ratio_numerator']=100-df.procurement_cost_percent
    df['economic_ratio_denominator']=df.procurement_cost_percent
    df['economic_profit_cost_ratio']=df.economic_ratio_numerator/df.economic_ratio_denominator
    df['eligibility']=np.select([df.demand_estimate.eq(0),df.profit_integer.eq(0),df.cost_integer.eq(0)],['ZERO_DEMAND','ZERO_PROFIT','ZERO_COST_POSITIVE_PROFIT'],default='ELIGIBLE')
    assert not df.duplicated(['decision_week','scenario_id','sku']).any()
    assert (df.revenue_integer==df.cost_integer+df.profit_integer).all()
    assert (df[['cost_integer','profit_integer']]>=0).all().all()
    assert df.groupby(['decision_week','scenario_id']).size().eq(44).all()
    return df.sort_values(['week_index','scenario_id','sku']).reset_index(drop=True)

def capacities(packages,cfg):
    rows=[]
    for (t,sid),g in packages.groupby(['week_index','scenario_id'],sort=True):
        costs=[int(c) for c in g.loc[g.eligibility.eq('ELIGIBLE'),'cost_integer']]
        n=len(costs); total=sum(costs); total_all=int(g.cost_integer.sum()); gcd=math.gcd(*costs) or 1
        assert int(g.profit_integer.sum()) < 2**63 and total_all < 2**63 and n<=64
        rows.append(dict(week_index=int(t),decision_week=g.decision_week.iloc[0],split=g.split.iloc[0],scenario_id=sid,
            total_cost_integer=total_all,eligible_positive_cost_sum=total,eligible_dp_items=n,gcd=gcd,
            total_demand=int(g.demand_estimate.sum()),total_profit_integer=int(g.profit_integer.sum())))
    totals=pd.DataFrame(rows)
    reference=exact_median(totals.loc[(totals.week_index<=78)&totals.scenario_id.eq('S2'),'total_cost_integer'])
    absolute={str(p):math.floor(reference*p/100) for p in cfg['budgets']['absolute_reference']['percentages']}
    inst=[]
    for row in totals.to_dict('records'):
        budgets=[('relative',p,row['total_cost_integer']*p//100) for p in cfg['budgets']['relative_percent_full']]
        if row['split']=='testing': budgets += [('absolute',int(p),b) for p,b in absolute.items()]
        for typ,p,b in budgets:
            capped=min(b,row['eligible_positive_cost_sum']); reduced=capped//row['gcd']; n=row['eligible_dp_items']
            # Exact state count bound for distinct integer costs, not allocation forecast for sparse DP.
            inst.append({**row,'instance_id':f"W{row['week_index']:02d}_{row['scenario_id']}_{typ}_{p}", 'budget_type':typ,'budget_level':p,'budget_integer':b,
                'capacity_capped':capped,'capacity_reduced':reduced,'dense_2d_bytes_uncapped':(n+1)*(b+1)*8,
                'dense_2d_bytes_reduced':(n+1)*(reduced+1)*8,'dense_1d_profit_bytes':(reduced+1)*8,
                'dense_1d_profit_mask_bytes':(reduced+1)*16,'sparse_frontier_state_upper_bound':min(2**n,reduced+1),
                'dense_main_arrays_over_target':(reduced+1)*16>cfg['resource_policy']['incremental_rss_target_bytes'],
                'dense_main_arrays_over_rss_limit':(reduced+1)*16>cfg['resource_policy']['peak_rss_limit_bytes']})
    return totals,pd.DataFrame(inst),reference,absolute

def run(root, source_dir=None):
    root=Path(root); cfg=json.loads((root/'experiment_config.json').read_text())
    source_dir=Path(source_dir) if source_dir else None
    paths={k: (source_dir/Path(cfg['data'][k+'_path']).name if source_dir else root/cfg['data'][k+'_path']) for k in ('processed',)}
    hashes={k:digest(p) for k,p in paths.items()}; assert hashes['processed']==cfg['data']['sha256']['processed']
    weeks,skus,panel=load_panel(paths['processed'],cfg)
    # Restrict development input itself, not merely the scoring rows.
    dev_panel={s:rows[:78] for s,rows in panel.items()}
    dev=predictions(dev_panel,weeks[:78],skus,range(9,79),METHODS)
    ev=evaluation(dev,dev_panel); score=metrics(ev,['method'])
    order=cfg['demand']['tie_preference']; selected=min(METHODS,key=lambda m:(int(score.loc[score.method.eq(m),'sum_absolute_error'].iloc[0]),order.index(m)))
    assert cfg['demand']['selected_method'] in (None, selected), 'Locked demand method differs from recalculation'
    pred=pd.concat([dev[dev.method.eq(selected)],predictions(panel,weeks,skus,range(79,99),[selected])],ignore_index=True)
    pred['split']=np.where(pred.week_index<=78,'development','testing')
    mapping=mappings(skus,cfg); assert mapping.equals(mappings(skus,cfg))
    packages=build_packages(pred,mapping); totals,instances,reference,absolute=capacities(packages,cfg)
    assert cfg['budgets']['absolute_values_integer'] in (None, absolute), 'Locked absolute budgets differ from recalculation'
    # Actual target file kept separate; not read by the parameter construction.
    actual=pd.DataFrame([dict(week_index=t,decision_week=weeks[t-1],sku=s,actual_weekly_sales=panel[s][t-1][1],actual_weekly_price=str(panel[s][t-1][2])) for t in range(79,99) for s in skus])
    checks=[]
    def check(name,condition):
        assert condition,name
        checks.append({'check':name,'status':'PASS'})
    check('equal validation targets',score.n.eq(3080).all() and len(ev)==9240)
    check('all history ends before target', (pred.history_end<pred.decision_week).all())
    for t in range(9,99):
        changed={s:rows[:t-1]+[(r[0],r[1]+999999,r[2]+D('9999')) for r in rows[t-1:]] for s,rows in panel.items()}
        assert predictions(changed,weeks,skus,[t],METHODS).equals(predictions(panel,weeks,skus,[t],METHODS)), t
    check('target/future mutation invariant through full forecast function for every target and SKU',True)
    mutated={s:rows[:78]+[(r[0],r[1]+999999,r[2]+D('9999')) for r in rows[78:]] for s,rows in panel.items()}
    dev_again=predictions(mutated,weeks,skus,range(9,79),METHODS)
    check('test mutation leaves development forecasts and scores identical',dev.equals(dev_again) and ev.equals(evaluation(dev_again,mutated)))
    test_first=predictions(mutated,weeks,skus,[79],[selected]); check('week 79 forecasts unaffected by test mutation', test_first.equals(predictions(panel,weeks,skus,[79],[selected])))
    _,_,dev_ref,dev_abs=capacities(build_packages(dev[dev.method.eq(selected)],mapping),cfg)
    check('absolute reference independent of testing',reference==dev_ref and absolute==dev_abs)
    check('exact half-up examples',half_up(D('2.5'))==3 and half_up(D('1.005'),2)==D('1.01') and package(1,101,50)==(101,51,50))
    check('9 fixed cost maps x 44',len(mapping)==396 and mapping.groupby('scenario_id').size().eq(44).all())
    check('parameter rows and identities',len(packages)==35640 and (packages.revenue_integer==packages.cost_integer+packages.profit_integer).all())
    check('no actual columns in solver inputs',not any(c.startswith('actual') for c in packages.columns))
    check('instance counts',len(instances)==8640 and len(instances[instances.split.eq('testing')])==2340)
    check('all integer costs/profits nonnegative and bitmask fits', (packages[['cost_integer','profit_integer']]>=0).all().all() and instances.eligible_dp_items.max()<=64)
    check('source hashes unchanged',hashes=={k:digest(p) for k,p in paths.items()})
    data=root/'data/derived'; result=root/'results/parameters'; data.mkdir(parents=True,exist_ok=True); result.mkdir(parents=True,exist_ok=True)
    for name,df in [('demand_forecasts',pred),('cost_scenarios',mapping),('optimization_dataset',packages),('testing_actuals',actual)]: df.to_csv(data/(name+'.csv'),index=False)
    for name,df in [('development_forecast_errors',ev),('forecast_validation',score),('forecast_validation_by_sku',metrics(ev,['method','sku'])),('forecast_validation_by_week',metrics(ev,['method','week_index'])),('package_totals',totals),('instance_capacity_memory',instances),('parameter_checks',pd.DataFrame(checks))]: df.to_csv(result/(name+'.csv'),index=False)
    test=instances[instances.split.eq('testing')]; devinst=instances[instances.split.eq('development')]
    summary={'selected_method':selected,'reference_median_integer':str(reference),'absolute_values_integer':absolute,'validation':score.to_dict('records'),'source_sha256':hashes,'versions':{'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__},'checks':checks,'rows':{'forecast':len(pred),'packages':len(packages),'cost_map':len(mapping),'actuals':len(actual),'development_instances':len(devinst),'testing_instances':len(test)},'eligibility':packages.eligibility.value_counts().to_dict(),'memory':{split:{'max_budget_integer':int(g.budget_integer.max()),'max_reduced_capacity':int(g.capacity_reduced.max()),'max_dense_bytes':int(g.dense_1d_profit_mask_bytes.max()),'over_target':int(g.dense_main_arrays_over_target.sum()),'over_rss_limit':int(g.dense_main_arrays_over_rss_limit.sum()),'gcd_gt_one':int(g.gcd.gt(1).sum()),'instances':len(g)} for split,g in [('development',devinst),('testing',test)]}}
    (result/'parameter_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    return summary

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1]); parser.add_argument('--source-dir',type=Path); args=parser.parse_args(); print(json.dumps(run(args.root,args.source_dir),indent=2))
