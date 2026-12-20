"""Synthetic functional examples, not model measurements or training data."""
import copy
import json
from pathlib import Path
try:
    from . import core
    from .environment import TSPEnv
except ImportError:
    import core
    from environment import TSPEnv

CONTEXT='{"context":"A regional retailer is planning routine deliveries."}'
MODEL='synthetic-test-model'


class ScriptedModel:
    """Test double: returns supplied strings, never performs model inference."""
    def __init__(self, responses, name=MODEL):
        self.name=name
        self.responses=iter(responses)
        self.calls=[]

    def complete(self,messages,sampling,seed):
        self.calls.append(copy.deepcopy(dict(model=self.name,messages=messages,seed=seed,**sampling)))
        return next(self.responses)


def specification(n=4, seed=100001):
    return dict(id=f'example_N{n}_{seed}',domain='tsp',level=f'N{n}',split='example',
                seed=seed,controls={'n':n},model=MODEL)


def instance():
    return TSPEnv(ScriptedModel([CONTEXT])).render_instance(specification())


def dev_set():
    """Load fixed DEV questions without model observations."""
    rows=[]
    for x in json.loads((Path(__file__).resolve().parent/'fixtures/dev.json').read_text()):
        ir=core.build_canonical_ir(x['instance_id'],x['cities'],x['matrix'])
        rows.append(dict(id=x['id'],domain='tsp',level=x['level'],split='dev',
                         package=dict(question=x['question'],canonical_ir=ir,answer=x['answer'],
                                      metadata={'subtour_exposing':True})))
    return rows


def observations():
    """Construct analytic test labels: plain 6/12, assisted 9/12 per level."""
    rows=[]
    for index,q in enumerate(dev_set()):
        i=index%12
        for condition in ('no_aux','aux'):
            raw=i<6 if condition=='no_aux' else i<10
            joint=i<3 if condition=='no_aux' else i<9
            rows.append(dict(question_id=q['id'],domain='tsp',level=q['level'],condition=condition,
                             seed=42,model=MODEL,status='validated',raw_accepted=raw,
                             accepted=joint,synthetic_test_label=True))
    return rows


def program(row,mtz=True):
    """Handwritten test program derived from coefficients; contains no oracle."""
    ir=row['package']['canonical_ir']
    code=f'''import gurobipy as gp
from gurobipy import GRB
n={ir['city_count']!r}
c={ir['matrix']!r}
model=gp.Model()
model.Params.OutputFlag=0
x=model.addVars([(i,j) for i in range(n) for j in range(n) if i!=j],vtype=GRB.BINARY,name="x")
for i in range(n):
    model.addConstr(gp.quicksum(x[i,j] for j in range(n) if j!=i)==1)
    model.addConstr(gp.quicksum(x[j,i] for j in range(n) if j!=i)==1)
'''
    if mtz:
        code+='''u=model.addVars(range(1,n),lb=1,ub=n-1,name="u")
for i in range(1,n):
    for j in range(1,n):
        if i!=j:model.addConstr(u[i]-u[j]+n*x[i,j]<=n-1)
'''
    code+='''model.setObjective(gp.quicksum(c[i][j]*x[i,j] for i,j in x),GRB.MINIMIZE)
model.optimize()
print("Just print the best solution:",model.ObjVal)
'''
    return '<think>MTZ eliminates subtours.</think><model>Degree and MTZ order constraints.</model><python>\n'+code+'</python>'
