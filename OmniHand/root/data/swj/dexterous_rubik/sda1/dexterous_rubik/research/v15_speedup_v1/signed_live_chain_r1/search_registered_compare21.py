
import json
from autonomous_signed_solver_r3 import grid,goal,skill,order,step,inv,signed_edge
from pathlib import Path
cfg=json.loads(Path('../signed_solver_app_r2_bimanual_r2/template.json').read_text())
edges=set(cfg['cases'])
scramble="U F D B' U' F D' B U F' U"
initial=grid(scramble)
def expand(starts, depth, reverse=False):
 seen=dict(starts); layer=seen.copy()
 for _ in range(depth):
  nxt={}
  for (g,f,previous),path in layer.items():
   pre=step((g,f),inv[previous]) if reverse else None
   for i in range(4):
    a,b=(i,previous) if reverse else (previous,i)
    if signed_edge(skill[a],skill[b]) not in edges: continue
    state=(*pre,i) if reverse else (*step((g,f),i),i)
    if state not in seen and state not in nxt:
     nxt[state]=(previous,)+path if reverse else path+(i,)
  seen.update(nxt);layer=nxt
 return seen
back=expand({(goal,f,i):() for f in range(4) for i in range(4)},10,True)
best=None
for ref in cfg['first_entrances']:
 f=order.index(ref['face']); i=0 if ref['clockwise'] else 1
 front=expand({(*step((initial,f),i),i):(i,)},10)
 for state,prefix in front.items():
  if state not in back: continue
  path=prefix+back[state]
  state=(initial,f)
  turns=[];faces=[]
  for j in path:
   if j<2: turns.append(order[state[1]]+("'" if j else ""))
   state=step(state,j);faces.append(order[state[1]])
  assert state[0]==goal
  score=(len(path),sum(x in 'BD' for x in faces),ref['face']!='F',ref['clockwise'],path)
  if best is None or score<best[0]:
   best=(score,dict(skills=[skill[j] for j in path],planned_turns=turns,work_faces=faces,starting_face=ref['face'],path_length=len(path),first_entrance=ref['path'],search_depth=[11,10],nodes=[len(front),len(back)]))
assert best is not None
print(json.dumps(dict(best[1], initial_facelets=initial, scramble=scramble, caller_supplied_sequence=False, registered_edges=sorted(edges))))


