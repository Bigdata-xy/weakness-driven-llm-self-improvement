"""Handwritten synthetic programs and labels for software tests, not model results."""
import copy
import json
from pathlib import Path
try:
    from .environment import JobShopEnv
    from .implementation import reference
    from . import numerical
except ImportError:
    from environment import JobShopEnv
    from implementation import reference
    import numerical

MODEL='synthetic-test-model'
SHELLS={
    'context':'A specialist workshop assembles custom instruments for visiting laboratories.',
    'operation_intro':'The following data list the required operations and their processing durations.',
    'precedence':'Each nonnegative start time respects the stated within-job precedence sequence.',
    'machine_capacity':'Binary ordering decisions prevent operations on the same machine from overlapping.',
    'objective':'Minimize the makespan, the earliest time when all operations finish.',
}

class ScriptedModel:
    def __init__(self,responses,name=MODEL):self.name=name;self.responses=iter(responses);self.calls=[]
    def complete(self,messages,sampling,seed):
        self.calls.append(copy.deepcopy(dict(model=self.name,messages=messages,seed=seed,**sampling)))
        return next(self.responses)

def test_registry():
    """Explicit empty protection list, synthetic testing only."""
    return {'records':[]}

def specification(level='D1',seed=100001,focus=None,profile='original',mode='P5_machine_groups'):
    focus=focus or ('F1_precedence_chain_completion' if level=='D0' else 'F4_operation_key_consistency')
    return dict(id=f'example_{level}_{seed}',domain='jobshop',level=level,split='example',model=MODEL,seed=seed,
        controls=dict(difficulty=level,conflict_mode=mode,compiler_focus=focus,guidance_strength='G3',
                      identity_profile_id='I0_canonical_zero_based',surface_ordinal=0,expression_profile=profile))

def instance():
    return JobShopEnv(ScriptedModel([json.dumps(SHELLS)]),protected_registry=test_registry()).render_instance(specification())

def program(row,profile='C1_tuple_operation_keys'):
    p=row['package']
    response=reference.render_reference_response(p['instance'],p['oracle'],implementation_profile_id=profile)
    return numerical.apply_numeric_safety_repair(response)[0]

def dev_set():
    rows=[]
    for path in sorted((Path(__file__).resolve().parent/'fixtures/dev').glob('*.json')):
        rows.extend(json.loads(path.read_text()))
    return rows

def observations():
    rows=[]
    for index,x in enumerate(dev_set()):
        i=index%12
        for condition in ('no_aux','aux'):
            rows.append(dict(question_id=x['id'],domain='jobshop',level=x['level'],condition=condition,seed=42,
                model=MODEL,status='validated',raw_accepted=i<(6 if condition=='no_aux' else 10),
                accepted=i<(3 if condition=='no_aux' else 9),synthetic_test_label=True))
    return rows
