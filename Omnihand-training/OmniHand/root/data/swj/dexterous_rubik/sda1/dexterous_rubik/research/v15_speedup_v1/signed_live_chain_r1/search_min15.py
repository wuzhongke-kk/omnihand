"""Exact bidirectional shortest skill search for an F operating entrance."""
from itertools import product
import json
import random
from collections import deque
from plan_four_turns import FACES,grid,permutation

order='FUBD'
moves={f+s:permutation(f+s) for f,s in product(order,('',"'"))}
inv=(1,0,3,2)
skill=('05+','05-','01+','01-')
goal=grid()
def step(state,i):
    g,face=state
    if i>=2:return g,(face+(1 if i==2 else -1))%4
    token=order[face]+('' if i==0 else "'")
    return ''.join(g[k] for k in moves[token]),face
def bfs(starts,limit):
    q=deque((s,0) for s in starts)
    tab={s:() for s in starts}
    while q:
        s,dep=q.popleft()
        if dep>=limit:continue
        for i in range(4):
            nxt=step(s,i)
            if nxt not in tab:
                tab[nxt]=tab[s]+(i,)
                q.append((nxt,dep+1))
    return tab
back=bfs([(goal,i) for i in range(4)],8)
def solve(g):
    a=bfs([(g,0)],7)
    joined=((x+tuple(inv[i] for i in back[k][::-1])) for k,x in a.items() if k in back)
    return min(joined,key=len,default=None)
def turns(path):
    w=0; out=[]; faces=[]
    for i in path:
        if i>=2:w=(w+(1 if i==2 else -1))%4
        else:out.append(order[w]+('' if i==0 else "'"))
        faces.append(order[w])
    return out,faces
rng=random.Random(1531)
chosen=[]
for _ in range(30000):
    # Draw real alternating F/U layer scrambles; execute their inverse to generate
    # candidate witnesses, then certify the lower bound allowing all four faces.
    groups=rng.choice((5,6,7))
    lengths=[1]*groups
    for j in rng.sample(range(groups),rng.randint(0,min(groups,16-2*groups))):lengths[j]+=1
    a=[(i%2,rng.choice((0,1)),n) for i,n in enumerate(lengths)]
    path=[]
    for j,(f,s,n) in enumerate(a):
        if j:path.append(2 if f else 3)
        path.extend([s]*n)
    if not 14<=len(path)<=15:continue
    ts,w=turns(path)
    sc=' '.join(t[0] if t.endswith("'") else t+"'" for t in ts[::-1])
    g=grid(sc); optimum=solve(g)
    if optimum is None or len(optimum)!=len(path):continue
    key=(len(path),sum(t=='U' for t in ts),len(ts),tuple(path))
    if any(c['facelets']==g for c in chosen):continue
    chosen.append(dict(key=key, facelets=g, scramble=sc, skills=[skill[i] for i in path],planned_turns=ts,work_faces=w,minimum=len(optimum)))
    if len(chosen)==18:break
print(json.dumps(sorted(chosen,key=lambda c:(-c['minimum'],c['key'][1:]))[:8],indent=2))
