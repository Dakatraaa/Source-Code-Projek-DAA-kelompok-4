import csv
import hashlib
from pathlib import Path
from .solver_common import parse_instance


def load_instance(root, instance_id, *, allow_testing=False):
    root=Path(root)
    with (root/'results/parameters/instance_capacity_memory.csv').open(newline='',encoding='utf-8-sig') as f:
        matches=[r for r in csv.DictReader(f) if r['instance_id']==instance_id]
    if len(matches)!=1:
        raise ValueError('Instance ID missing or duplicate')
    meta=matches[0]
    if meta['split']!='development' and not allow_testing:
        raise ValueError('Testing gate is closed; only development is permitted')
    rows=[]
    with (root/'data/derived/optimization_dataset.csv').open(newline='',encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            if r['week_index']!=meta['week_index'] or r['scenario_id']!=meta['scenario_id']:
                continue
            if r['split']!=meta['split']:
                raise ValueError('Inconsistent split')
            rows.append(r)
    if len(rows)!=44 or len({int(r['sku']) for r in rows})!=44:
        raise ValueError('Expected 44 unique retail SKU')
    if sum(int(r['cost_integer']) for r in rows)!=int(meta['total_cost_integer']):
        raise ValueError('Cost total mismatch')
    mapping={}
    with (root/'data/derived/cost_scenarios.csv').open(newline='',encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            if r['scenario_id']==meta['scenario_id']:
                sku=int(r['sku'])
                if sku in mapping:
                    raise ValueError('Duplicate cost mapping')
                mapping[sku]=int(r['procurement_cost_percent'])
    if set(mapping)!={int(r['sku']) for r in rows}:
        raise ValueError('Cost mapping incomplete')
    if meta['budget_type']=='relative' and int(meta['budget_integer'])!=int(meta['total_cost_integer'])*int(meta['budget_level'])//100:
        raise ValueError('Relative budget mismatch')
    items=[]
    for r in rows:
        cost,profit,revenue,a=map(int,(r['cost_integer'],r['profit_integer'],r['revenue_integer'],r['procurement_cost_percent']))
        q,p=map(int,(r['demand_estimate'],r['selling_price_integer']))
        num,den=map(int,(r['economic_ratio_numerator'],r['economic_ratio_denominator']))
        if not (40<=a<=80 and a==mapping[int(r['sku'])] and (num,den)==(100-a,a) and q*p==revenue and cost==(revenue*a+50)//100 and revenue==cost+profit):
            raise ValueError('Retail parameter identity mismatch')
        if r['eligibility']=='ELIGIBLE':
            items.append(dict(sku=int(r['sku']),cost_integer=cost,profit_integer=profit,ratio_numerator=num,ratio_denominator=den))
        elif q!=0 and profit!=0:
            raise ValueError('Unexpected eligibility flag')
    data=dict(instance_id=instance_id,budget_integer=int(meta['budget_integer']),items=items)
    parse_instance(data)
    return data,meta


def verify_derived_hashes(root, config):
    for rel, expected in config['input_sha256'].items():
        if hashlib.sha256((Path(root)/rel).read_bytes()).hexdigest()!=expected:
            raise ValueError(f'Baseline hash mismatch: {rel}')
