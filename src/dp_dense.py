import numpy as np

def dense_dp(items, capacity, guard):
    if not items or capacity==0:
        return 0,{'array_bytes':0,'scratch_bytes':0,'preflight_bytes':0}
    k=min(guard.policy.block_size,capacity+1)
    estimate=16*(capacity+1)+32*k
    guard.check(estimate)
    profits=np.zeros(capacity+1,dtype=np.int64)
    masks=np.zeros(capacity+1,dtype=np.uint64)
    candidate=np.empty(k,dtype=np.int64)
    candidate_mask=np.empty(k,dtype=np.uint64)
    improve=np.empty(k,dtype=np.bool_)
    for cost, value, bit in items:
        if cost>capacity:
            continue
        for high in range(capacity+1,cost,-k):
            low=max(cost,high-k)
            size=high-low
            cand=candidate[:size]; cm=candidate_mask[:size]; take=improve[:size]
            np.copyto(cand,profits[low-cost:high-cost])
            np.copyto(cm,masks[low-cost:high-cost])
            np.add(cand,value,out=cand)
            np.bitwise_or(cm,np.uint64(bit),out=cm)
            np.greater(cand,profits[low:high],out=take)
            np.copyto(profits[low:high],cand,where=take)
            np.copyto(masks[low:high],cm,where=take)
        guard.check()
    # First maximum gives minimum feasible cost; equality skips highest current bit.
    best=int(np.argmax(profits))
    return int(masks[best]),{'array_bytes':profits.nbytes+masks.nbytes,'scratch_bytes':candidate.nbytes+candidate_mask.nbytes+improve.nbytes,'preflight_bytes':estimate}
