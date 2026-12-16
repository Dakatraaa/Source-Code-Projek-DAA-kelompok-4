from .solver_common import (ALGORITHMS, Policy, Guard, parse_instance, preprocess, reduced, result, failure, MemoryLimit, SolveTimeout)
from .greedy import greedy
from .dp_dense import dense_dp


def solve(data, algorithm, policy=None, *, use_gcd=True, prune=True):
    if algorithm not in ('greedy','dp_dense'):
        raise ValueError('Unknown algorithm')
    name=data.get('instance_id') if isinstance(data,dict) else None
    name=name if isinstance(name,str) and name else 'INVALID_INPUT'
    try:
        instance=parse_instance(data)
        guard=Guard(policy or Policy())
        guard.check()
        free,positive=preprocess(instance)
        if algorithm=='greedy':
            mask,stats=greedy(instance,free,positive,guard)
            out=result(instance,algorithm,mask)
        else:
            g,b,items=reduced(instance,positive,use_gcd)
            mask,stats=dense_dp(items,b,guard)
            out=result(instance,algorithm,mask|free,g,b)
        guard.check()
        return out,stats
    except (MemoryLimit,MemoryError) as e:
        return failure(name,algorithm,'MEMORY_LIMIT',e),{}
    except SolveTimeout as e:
        return failure(name,algorithm,'TIMEOUT',e),{}
    except Exception as e:
        return failure(name,algorithm,'ERROR',f'{type(e).__name__}: {e}'),{}
