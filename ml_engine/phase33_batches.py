"""Deterministic training batches for the Phase 3.3 manifest."""
import random
from collections import defaultdict


def batches(rows, epoch, seed=42):
    rng = random.Random(seed+epoch)
    pools = defaultdict(list)
    for row in rows:
        if row["split"]=="train":
            pools[row["source"],int(row["label"])].append(row)
    quotas = {(source,y):size for source,size in [("ffpp",6),("celeb",2)] for y in (0,1)}
    if set(pools)!=set(quotas) or any(len(pools[k])<q for k,q in quotas.items()):
        raise ValueError("Training pools missing or too small")
    steps = max((len(pools[k])+q-1)//q for k,q in quotas.items())
    queues = defaultdict(list)
    for _ in range(steps):
        batch = []
        for key,n in quotas.items():
            pool = queues[key]
            if len(pool)<n:
                refill = pools[key].copy()
                rng.shuffle(refill)
                tail = {r["path"] for r in pool}
                refill.sort(key=lambda r: r["path"] not in tail)
                pool[:0] = refill
            batch.extend(pool[-n:])
            del pool[-n:]
        rng.shuffle(batch)
        yield batch
