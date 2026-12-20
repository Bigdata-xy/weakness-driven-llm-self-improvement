"""Standalone SOCP generation, solving, execution/structure gates and DEV feedback."""
from __future__ import annotations
import copy
import hashlib
import json
from pathlib import Path
import sys

try:
    from .implementation import generator, guidance, renderer, solver, validate, protected
    from . import raw_execution, rewriting
except ImportError:
    from implementation import generator, guidance, renderer, solver, validate, protected
    import raw_execution, rewriting

ROOT=Path(__file__).resolve().parent


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()


def math_hash(package):
    keys=('A_eq','b_eq','c','cones','n','semantic_variant')
    return digest({'domain':'socp','mathematics':{k:package['instance'][k] for k in keys}})


class SOCPEnv:
    """A model client exposes name and complete(messages, sampling, seed).

    test_set_B: paired fixed DEV, 48 questions, 12 per D1/D2/D3/D4.
    aux_prompt_P: canonical G2 template; semantic/focus routing is preserved.
    protected_registry: caller-supplied isolation hashes, required for collection.
    """
    def __init__(self,model,aux_prompt_P=None,test_set_B=None,template_T=None,*,protected_registry=None):
        self.config=json.loads((ROOT/'config.json').read_text())
        self.M=model
        self.P_a=self.config['guidance']
        self.B=copy.deepcopy(test_set_B)
        self.T={key:self.config[key] for key in ('system','user')}
        self.registry=copy.deepcopy(protected_registry)
        self.last_generation_audit=[]
        if aux_prompt_P is not None and aux_prompt_P!=self.P_a:
            raise ValueError('Use the structural guidance specified in config.json')
        if template_T is not None and template_T!=self.T:
            raise ValueError('Use the response template specified in config.json')
        if model is not None and (not hasattr(model,'name') or not callable(getattr(model,'complete',None))):
            raise TypeError('model must expose name and complete(messages, sampling, seed)')

    def _registry(self):
        required=('protected_question_sha256','protected_normalized_surface_sha256',
                  'protected_numeric_sequence_sha256','protected_artifact_sha256')
        if self.registry is None or any(not isinstance(self.registry.get(k),list) for k in required):
            raise ValueError('Provide an explicit protected_registry; isolation checks are not optional')
        return self.registry

    def guidance(self,instance):
        p=instance.get('package',instance)
        return guidance.guidance(p['instance'],self.config['guidance_level'])

    def make_messages(self,instance):
        p=instance.get('package',instance)
        result={}
        for condition,aux in (('no_aux',''),('aux',self.guidance(p))):
            content=p['question']+('\n\n'+aux if aux else '')
            result[condition]=[{'role':'system','content':self.T['system']},
                               {'role':'user','content':self.T['user'].replace('{question}',content)}]
        return result

    def render_instance(self,specification):
        """Generate immutable coefficients, then collect and check seven prose shells."""
        if self.M is None:raise ValueError('Rendering requires a model client')
        registry=self._registry()
        spec=copy.deepcopy(specification)
        if spec['domain']!='socp' or spec['model']!=self.M.name:
            raise ValueError('Specification domain/model mismatch')
        controls={k:v for k,v in spec['controls'].items() if k!='expression_profile'}
        if spec['level']!=controls['difficulty'] or spec['level'] not in self.config['levels']:
            raise ValueError('Level and difficulty disagree')
        instance=generator.generate_instance(seed=spec['seed'],**controls)
        package={'instance':instance,'question':renderer.render_question(instance)}
        mathematical_hash=math_hash(package)
        previous=None
        error=None
        for attempt in range(self.config['rewrite_attempts']):
            messages=rewriting.rewrite_messages(package)
            if previous is not None:
                messages += [{'role':'assistant','content':previous},{'role':'user','content':
                    'The previous JSON failed the mechanical language-shell checks. Return a corrected JSON object only. '
                    'Use all required keys, one short alphabetic English sentence per value, and do not copy any mathematics.'}]
            previous=self.M.complete(messages,copy.deepcopy(self.config['rewrite_sampling']),spec['seed']+attempt*13)
            shells=rewriting.extract_json_object(previous)
            check=renderer.validate_rewrite_shells(shells)
            if not check['valid']:
                error=check
                continue
            updated=copy.deepcopy(package)
            updated.update(question=renderer.render_question(instance,shells),
                           rewrite={'provenance':'small_model','shells':shells,'validation':check})
            leakage=protected.leakage_report(updated['question'],'',registry)
            if not leakage['all_quality_gates_pass']:
                error=leakage
                continue
            updated['protected_audit']=leakage
            if math_hash(updated)!=mathematical_hash:raise AssertionError('Mathematics changed')
            package=updated
            break
        else:
            raise ValueError(f'No valid model language shell within fixed rewrite budget: {error}')
        return dict(status='prepared',id=spec['id'],domain='socp',level=spec['level'],split=spec['split'],
                    spec=spec,package=package,math_sha256=mathematical_hash,
                    question_sha256=digest(package['question']),messages=self.make_messages(package))

    def solve(self,instance,*,standard_convex=True):
        """Solve the intended convex model, or the literal double-cone diagnostic."""
        p=instance.get('package',instance)
        return solver.solve(p.get('instance',p),standard_convex=standard_convex)

    def verify(self,x,y,a=None,*,condition='aux',seed=42,model_name=None):
        """Accept raw execution AND structural gates; semantic prose is diagnostic."""
        registry=self._registry()
        if x['domain']!='socp' or condition not in ('no_aux','aux'):raise ValueError('Invalid task or condition')
        p=x['package'];expected=float(p['instance']['oracle']['canonical_standard_socp']['objective'])
        if a is not None and float(a['objective'] if isinstance(a,dict) else a)!=expected:
            raise ValueError('Reference does not match the instance oracle')
        details=validate.validate_completion(y,p['instance'],python_bin=Path(sys.executable),
                    timeout=self.config['execution_timeout'],objective_tolerance=self.config['objective_tolerance'])
        leakage=protected.leakage_report(p['question'],y,registry)
        details['source_curation_leakage_report']=leakage
        gates=details.get('gates',{})
        strict=bool(details.get('accepted') and leakage['all_quality_gates_pass'])
        structured=bool(gates) and all(v for k,v in gates.items() if k!='semantic_explanation_present')
        structured=bool(structured and leakage['all_quality_gates_pass'])
        raw=raw_execution.grade(y,expected,self.config['execution_timeout'])
        return dict(status='validated',question_id=x['id'],domain='socp',level=x['level'],
            model=model_name or (self.M.name if self.M is not None else 'unspecified'),condition=condition,seed=seed,
            strict_accepted=strict,structured_accepted=structured,raw_accepted=raw['accepted'],
            accepted=bool(structured and raw['accepted']),response=y,raw_execution=raw,
            raw_response_sha256=digest(y),postprocessing_repairs=[],validation=details)

    def collect_verify_response(self,x,*,condition='aux',seed=42):
        if self.M is None:raise ValueError('A model client is required')
        self._registry()
        if condition not in ('no_aux','aux'):raise ValueError('Invalid condition')
        y=self.M.complete(self.make_messages(x)[condition],copy.deepcopy(self.config['sampling']),seed)
        return self.verify(x,y,condition=condition,seed=seed)

    def generate_instance(self,seed,n,p=None):
        """Retain accepted trajectories from n planned candidates; no quota refill."""
        if p is None or n<0 or len(p)!=n:raise ValueError('Provide n candidate specifications in p')
        result=[];self.last_generation_audit=[]
        for spec in p:
            x=self.render_instance(spec)
            v=self.collect_verify_response(x,seed=seed)
            self.last_generation_audit.append({'instance':x,'validation':v})
            if v['accepted']:
                result.append((x,v['response'],copy.deepcopy(x['package']['instance']['oracle']['canonical_standard_socp'])))
        return result

    def capability_estimation(self,records=None):
        """Paired DEV: plain execution rate, assisted joint rate, plain joint diagnostic."""
        if self.B is None:raise ValueError('Provide the 48-item fixed SOCP DEV')
        ids={x['id']:x for x in self.B};levels=self.config['levels']
        if len(self.B)!=48 or len(ids)!=48 or any(x['domain']!='socp' for x in self.B):
            raise ValueError('DEV must contain 48 distinct SOCP instances')
        if any(sum(x['level']==level for x in self.B)!=12 for level in levels):
            raise ValueError('DEV must contain 12 instances per level')
        if records is None:
            records=[self.collect_verify_response(x,condition=c,seed=42) for x in self.B for c in ('no_aux','aux')]
        keys={(v['question_id'],v['condition']) for v in records}
        if len(records)!=96 or keys!={(i,c) for i in ids for c in ('no_aux','aux')}:
            raise ValueError('Expected exactly 96 paired DEV observations')
        models={v['model'] for v in records}
        if len(models)!=1 or (self.M is not None and models!={self.M.name}):raise ValueError('DEV observations must use one model')
        for v in records:
            if v['domain']!='socp' or v['status']!='validated' or v['seed']!=42 or v['level']!=ids[v['question_id']]['level']:
                raise ValueError('Observation identity/level/seed mismatch')
        by_level={}
        for level in levels:
            no=[v for v in records if v['level']==level and v['condition']=='no_aux']
            aux=[v for v in records if v['level']==level and v['condition']=='aux']
            a=sum(v['raw_accepted'] for v in no);b=sum(v['accepted'] for v in aux)
            by_level[level]=dict(n=12,raw_correct=a,aux_correct=b,raw_p1=a/12,aux_p1=b/12,
                                 no_aux_joint_p1=sum(v['accepted'] for v in no)/12)
        return dict(by_level=by_level,raw_p1=sum(v['raw_p1'] for v in by_level.values())/4,
                    aux_p1=sum(v['aux_p1'] for v in by_level.values())/4)

    @staticmethod
    def export_fixed_pool(rows):
        if any(row['domain']!='socp' for row in rows):raise ValueError('Expected SOCP training rows')
        return copy.deepcopy(rows)
