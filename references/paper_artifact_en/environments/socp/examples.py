"""Handwritten synthetic software tests, never measured model outputs."""
import copy
import json
from pathlib import Path
try:
    from .implementation import renderer,reference
    from .environment import SOCPEnv
except ImportError:
    from implementation import renderer,reference
    from environment import SOCPEnv

MODEL='synthetic-test-model'
SHELLS={
    'background':'A regional planning team examines a resource allocation proposal.',
    'variable_transition':'The following quantities describe the proposed operational decisions.',
    'objective_transition':'The performance measure is specified in the expression below.',
    'equality_transition':'The following equalities describe the stated balance requirements.',
    'affine_link_transition':'The auxiliary quantities are connected through the expressions below.',
    'cone_transition':'The conic relationships are described in the following statement.',
    'request_transition':'Please formulate and solve the stated optimization problem.',
}

class ScriptedModel:
    def __init__(self,responses,name=MODEL):
        self.name=name;self.responses=iter(responses);self.calls=[]
    def complete(self,messages,sampling,seed):
        self.calls.append(copy.deepcopy(dict(model=self.name,messages=messages,seed=seed,**sampling)))
        return next(self.responses)

def test_registry():
    """Explicit empty isolation registry, for synthetic demonstrations ONLY."""
    return {k:[] for k in ('protected_question_sha256','protected_normalized_surface_sha256',
                          'protected_numeric_sequence_sha256','protected_artifact_sha256')}

def specification(level='D1',seed=100001,variant='explicit_t_nonnegative_squared',focus='end_to_end'):
    return dict(id=f'example_{level}_{seed}',domain='socp',level=level,split='example',seed=seed,model=MODEL,
                controls=dict(difficulty=level,semantic_variant=variant,modeling_focus=focus))

def instance():
    return SOCPEnv(ScriptedModel([json.dumps(SHELLS)]),protected_registry=test_registry()).render_instance(specification())

def program(row):
    """Build a handwritten solver from coefficients only, not a reference objective."""
    return reference.reference_completion(row['package']['instance'])

def dev_set():
    rows=[]
    for path in sorted((Path(__file__).resolve().parent/'fixtures').glob('dev_*.json')):
        rows.extend(json.loads(path.read_text()))
    return rows

def observations():
    rows=[]
    for index,q in enumerate(dev_set()):
        i=index%12
        for c in ('no_aux','aux'):
            rows.append(dict(question_id=q['id'],domain='socp',level=q['level'],condition=c,seed=42,
                             model=MODEL,status='validated',raw_accepted=i<(6 if c=='no_aux' else 10),
                             accepted=i<(3 if c=='no_aux' else 9),synthetic_test_label=True))
    return rows
