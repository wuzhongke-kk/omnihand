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

def score_transition(state, index):
    # Equal-length routes prefer the already qualified F/U operating sector
    # and negative turns. Ordinary unit cost is used first, for every skill.
    return (int(state[1]>=2), int(index==0), int(index<2))


def add_score(a,b):
    return tuple(x+y for x,y in zip(a,b,strict=True))


def frontier(starts, depth, reverse=False):
    records={s:((0,0,0),()) for s in starts}
    level=records.copy()
    for _ in range(depth):
        upcoming={}
        for state,(cost,path) in level.items():
            for index in range(4):
                nxt=step(state,index)
                if nxt in records:
                    continue
                if reverse:
                    act=inv[index]
                    row=(add_score(cost, score_transition(nxt,act)), (act,)+path)
                else:
                    row=(add_score(cost, score_transition(state,index)), path+(index,))
                if nxt not in upcoming or row<upcoming[nxt]:
                    upcoming[nxt]=row
        records.update(upcoming)
        level=upcoming
    return records


def plan_from_facelets(initial, face):
    forward=frontier([(initial,order.index(face))],7)
    backward=frontier([(goal,i) for i in range(4)],8,reverse=True)
    routes=[]
    for join,(prefix_cost,prefix) in forward.items():
        if join not in backward:
            continue
        suffix_cost,suffix=backward[join]
        path=prefix+suffix
        routes.append((len(path),add_score(prefix_cost,suffix_cost),path))
    if not routes:
        raise ValueError('No solution found within 15 skills')
    distance,cost,path=min(routes)
    state=(initial,order.index(face))
    commands=[];logical=[];faces=[]
    for index in path:
        commands.append(skill[index])
        if index<2:logical.append(order[state[1]]+('' if index==0 else "'"))
        state=step(state,index)
        faces.append(order[state[1]])
    assert state[0]==goal
    return dict(skills=commands,planned_turns=logical,work_faces=faces,minimum_proven=distance,
                planned_from=initial,forward_states=len(forward),backward_states=len(backward),
                tie_breaker=['B/D working positions','positive turns','layer turns'])


def signed_edge(a,b):
    return f"{a[:2]}-{b[:2]}-{'p' if a[-1]=='+' else 'm'}{'p' if b[-1]=='+' else 'm'}"


def plan_registered_route(initial, face, previous, registered_edges, blocked_first=(), blocked_edges=()):
    from functools import lru_cache
    backward=frontier([(goal,i) for i in range(4)],8,reverse=True)
    blocked_edges=frozenset(blocked_edges)
    initial_state=initial,order.index(face)
    zero=(0,0,0)

    @lru_cache(None)
    def search(state, previous, steps_left, first):
        if state[0]==goal:return zero,()
        known=backward.get(state)
        if (len(known[1]) if known else 9)>steps_left:return None
        best=None
        for index, command in enumerate(skill):
            if first and command in blocked_first:continue
            if (state[0],order[state[1]],previous,command) in blocked_edges:continue
            if previous is not None and signed_edge(previous,command) not in registered_edges:continue
            nxt=step(state,index)
            suffix=search(nxt,command,steps_left-1,False)
            if suffix is None:continue
            score=score_transition(state,index)
            # At equal skill count the validated F/U positive half-turn realization
            # wins over two negative quarters. Single negative turns retain preference.
            if state[1]<2 and previous=='05-' and command=='05-':
                score=add_score(score,(0,3,0))
            candidate=(add_score(score,suffix[0]),(index,)+suffix[1])
            if best is None or candidate<best: best=candidate
        return best

    start_path=backward.get(initial_state)
    for limit in range(len(start_path[1]) if start_path else 9,16):
        route=search(initial_state,previous,limit,True)
        if route is None:continue
        path=route[1]
        state=initial_state
        movements=[];commands=[];faces=[]
        for index in path:
            command=skill[index]
            commands.append(command)
            if command.startswith('05'):
                movements.append(order[state[1]]+('' if index==0 else "'"))
            state=step(state,index)
            faces.append(order[state[1]])
        return dict(skills=commands,planned_turns=movements,work_faces=faces,
                    registered_shortest=len(path),planned_from=initial,starting_face=face)
    raise ValueError('No remaining route within 15 skills using registered transitions')
