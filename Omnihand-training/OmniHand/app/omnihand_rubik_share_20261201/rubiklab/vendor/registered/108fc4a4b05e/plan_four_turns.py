"""Find exact short logical solutions and map them to the existing signed skills."""
from collections import deque
from itertools import product

import numpy as np
from a3_rubik.cube import DOWN, FACES, NORMALS, RIGHT, facelets, logical_cubies, move_rotation


def grid(sequence=''):
    return facelets(logical_cubies(sequence))[0]


def inverse_turn(token):
    return token[0] if token.endswith("'") else token+"'"


def permutation(token):
    axis, rotation = move_rotation(token)
    out = [None]*54
    for fi,(normal,right,down) in enumerate(zip(NORMALS,RIGHT,DOWN,strict=True)):
        for row,col in product(range(3),repeat=2):
            pos=normal+(col-1)*right+(row-1)*down
            new_normal,new_pos=normal,pos
            if axis@pos>.5:
                new_pos,new_normal=np.rint(rotation@pos),np.rint(rotation@normal)
            new_face=int(np.argmax(NORMALS@new_normal))
            u=int(RIGHT[new_face]@new_pos)+1
            v=int(DOWN[new_face]@new_pos)+1
            out[new_face*9+v*3+u]=fi*9+row*3+col
    assert sorted(out)==list(range(54))
    return out


def solve_four(states):
    """Search by actual facelets, scoring one ±90° layer move per step."""
    wanted=set(states)
    solutions={}
    tokens=[f+s for f,s in product(FACES,('',"'"))]
    perms={token:permutation(token) for token in tokens}
    solved=grid()
    assert all(''.join(solved[i] for i in perms[t])==grid(t) for t in tokens)
    queue=deque([(solved,())])
    visited={solved}
    while queue and wanted:
        state,path=queue.popleft()
        if state in wanted:
            wanted.remove(state)
            solutions[state]=[inverse_turn(t) for t in reversed(path)]
        if len(path)==4:
            continue
        for token,perm in perms.items():
            after=''.join(state[i] for i in perm)
            if after not in visited:
                visited.add(after)
                queue.append((after,path+(token,)))
    assert not wanted
    return solutions


def compile_skills(turns, first_face, flip_rotation, allowed):
    maps={sign:{face:FACES[int(np.argmax(NORMALS @ (r.T @ vec)))]
                for face,vec in zip(FACES,NORMALS,strict=True)}
          for sign,r in [('+',flip_rotation),('-',flip_rotation.T)]}

    def edge(a,b):
        return f'{a[:2]}-{b[:2]}-{"p" if a[-1]=="+" else "m"}{"p" if b[-1]=="+" else "m"}'

    todo=deque([(0,first_face,(),())])
    seen=set()
    while todo:
        count,face,skills,work_faces=todo.popleft()
        if count==len(turns):
            return list(skills),list(work_faces),[edge(a,b) for a,b in zip(skills,skills[1:])]
        memo=(count,face,skills[-1:] )
        if memo in seen:continue
        seen.add(memo)
        choices=[]
        turn=turns[count]
        if face==turn[0]:
            choices.append(('05'+('-' if turn.endswith("'") else '+'),face,count+1))
        if skills:
            choices.extend(('01'+sign,table[face],count) for sign,table in maps.items())
        for skill,next_face,next_count in choices:
            if not skills or edge(skills[-1],skill) in allowed:
                todo.append((next_count,next_face,skills+(skill,),work_faces+(next_face,)))
    raise ValueError(f'No verified-edge skill path for {turns} from {first_face}')
