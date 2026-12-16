from dataclasses import dataclass
from math import gcd
import time
import psutil

MAX_INT = 2**63 - 1
VERSION = '1.0.0'
ALGORITHMS = ('greedy', 'dp_2d', 'dp_sparse', 'dp_dense')

class MemoryLimit(Exception):
    pass

class SolveTimeout(Exception):
    pass

@dataclass(frozen=True)
class Policy:
    incremental_bytes: int = 256 * 2**20
    peak_bytes: int = 512 * 2**20
    timeout_seconds: float = 60
    sample_seconds: float = .005
    block_size: int = 65536
    max_2d_cells: int = 1_000_000

    def __post_init__(self):
        import math
        if any(type(x) is not int or x <= 0 for x in (self.incremental_bytes,self.peak_bytes,self.block_size,self.max_2d_cells)):
            raise ValueError('Invalid resource limits')
        if self.block_size > 65536 or any(not math.isfinite(x) or x <= 0 for x in (self.timeout_seconds,self.sample_seconds)):
            raise ValueError('Invalid block size or timing limit')

@dataclass(frozen=True)
class Item:
    sku: int
    cost: int
    profit: int
    numerator: int
    denominator: int
    bit: int

@dataclass(frozen=True)
class Instance:
    instance_id: str
    budget: int
    items: tuple


def integer(v, minimum=0):
    if type(v) is not int or not minimum <= v <= MAX_INT:
        raise ValueError('Expected bounded integer, not float/bool')
    return v


def parse_instance(data):
    if not isinstance(data,dict) or set(data) != {'instance_id','budget_integer','items'}:
        raise ValueError('Invalid input keys')
    name = data['instance_id']
    if not isinstance(name,str) or not name:
        raise ValueError('Invalid instance_id')
    budget = integer(data['budget_integer'])
    rows = data['items']
    if not isinstance(rows,list) or len(rows)>64:
        raise ValueError('Expected at most 64 items')
    parsed = []
    for row in rows:
        if not isinstance(row,dict) or set(row) != {'sku','cost_integer','profit_integer','ratio_numerator','ratio_denominator'}:
            raise ValueError('Invalid item keys')
        parsed.append((integer(row['sku'],1),integer(row['cost_integer']),integer(row['profit_integer']),integer(row['ratio_numerator']),integer(row['ratio_denominator'],1)))
    parsed.sort()
    if len({r[0] for r in parsed}) != len(parsed):
        raise ValueError('Duplicate SKU')
    integer(sum(r[1] for r in parsed)); integer(sum(r[2] for r in parsed))
    return Instance(name,budget,tuple(Item(*row,1<<i) for i,row in enumerate(parsed)))


def preprocess(instance):
    free = sum(i.bit for i in instance.items if i.cost==0 and i.profit>0)
    positive = tuple(i for i in instance.items if i.cost>0 and i.profit>0)
    return free, positive


def reduced(instance, positive, use_gcd=True):
    g = gcd(*(i.cost for i in positive)) if positive and use_gcd else 1
    b = min(instance.budget,sum(i.cost for i in positive))//g
    return g,b,tuple((i.cost//g,i.profit,i.bit) for i in positive)


class Guard:
    def __init__(self, policy):
        self.policy=policy
        self.proc=psutil.Process()
        self.baseline=self.proc.memory_info().rss
        self.start=time.perf_counter()

    def check(self, estimate=0):
        if time.perf_counter()-self.start >= self.policy.timeout_seconds:
            raise SolveTimeout('Solver deadline exceeded')
        rss=self.proc.memory_info().rss
        if rss>=self.policy.peak_bytes:
            raise MemoryLimit('Process RSS limit exceeded')
        if estimate>min(self.policy.incremental_bytes,self.policy.peak_bytes-self.baseline,psutil.virtual_memory().available):
            raise MemoryLimit(f'Preflight estimate {estimate} bytes exceeds available policy budget')
        if rss-self.baseline>self.policy.incremental_bytes:
            raise MemoryLimit('Incremental RSS target exceeded')


def failure(name, algorithm, status, message):
    return dict(instance_id=name,algorithm=algorithm,solver_version=VERSION,status=status,cost_integer=None,profit_integer=None,selected_skus=None,selected_count=None,error_message=str(message) or status,capacity_reduced=None,gcd=None)


def result(instance, algorithm, mask, g=None, b=None):
    picked=[i for i in instance.items if mask&i.bit]
    cost=sum(i.cost for i in picked); profit=sum(i.profit for i in picked)
    if mask >> len(instance.items) or cost>instance.budget:
        raise RuntimeError('Invalid reconstruction')
    return dict(instance_id=instance.instance_id,algorithm=algorithm,solver_version=VERSION,status='SUCCESS',cost_integer=cost,profit_integer=profit,selected_skus=[i.sku for i in picked],selected_count=len(picked),error_message=None,capacity_reduced=b,gcd=g)
