"""Cases needed per smaller-group cell for an 80% chance of a certified pass (Section 5.4)."""
import numpy as np
rng=np.random.default_rng(11)
def p_pass(n,L,gap,p=0.6,ratio=10,reps=600,B=2000):
    N=np.array([n,n*ratio,n,n*ratio]); tp=np.array([p,p+gap,1-p,1-p+gap])
    obs=rng.binomial(N,tp,size=(reps,4))/N
    d=rng.binomial(N[None,None,:],obs[:,None,:],size=(reps,B,4))/N
    boot=np.maximum(abs(d[...,0]-d[...,1]),abs(d[...,2]-d[...,3]))
    return (np.percentile(boot,95,axis=1)<=L).mean()
for L in (0.15,0.10,0.05,0.03):
    for gap in (0.0,L/2):
        lo,hi=30,200000
        while hi/lo>1.03:
            mid=int(round((lo*hi)**0.5))
            if p_pass(mid,L,gap)>=0.8: hi=mid
            else: lo=mid
        print(f'limit {L} true gap {gap:.3f} -> smaller-group cell for 80% pass: {hi}')
