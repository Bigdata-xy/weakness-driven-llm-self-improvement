"""Standalone Job-shop generation, G3 assistance, validation and DEV feedback."""
from __future__ import annotations
import copy
import hashlib
import json
from pathlib import Path

try:
    from .implementation import core,canonical,guidance,postprocess,protected,solver,validate
    from . import surfaces,numerical,raw_execution
    from .feedback import estimate
except ImportError:
    from implementation import core,canonical,guidance,postprocess,protected,solver,validate
    import surfaces,numerical,raw_execution
    from feedback import estimate

ROOT=Path(__file__).resolve().parent

def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()

def math_hash(package):
    ir=package.get('canonical_ir') or canonical.build_canonical_ir(package['instance'])
    value={'operations':[{k:x[k] for k in ('key','processing_time')} for x in ir['operations']],
           'precedence':ir['precedence_arcs'],
           'conflicts':[{k:x[k] for k in ('first','second','lag_first_before_second','lag_second_before_first')} for x in ir['conflict_pairs']],
           'big_m':ir['big_m']}
    return digest({'domain':'jobshop','mathematics':value})

def json_safe(value):
    if isinstance(value,bytes):return value.decode('utf-8',errors='replace')
    if isinstance(value,dict):return {str(k):json_safe(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)):return [json_safe(v) for v in value]
    return value

class JobShopEnv:
    """model exposes name/complete; P_a='G3'; B is the fixed 72-question DEV."""
    def __init__(self,model,aux_prompt_P=None,test_set_B=None,template_T=None,*,protected_registry=None):
        self.config=json.loads((ROOT/'config.json').read_text())
        self.M=model;self.P_a=self.config['guidance_strength'];self.B=copy.deepcopy(test_set_B)
        self.T={k:self.config[k] for k in ('system','user')}
        self.registry=copy.deepcopy(protected_registry);self.last_generation_audit=[]
        if aux_prompt_P is not None and aux_prompt_P!=self.P_a:raise ValueError('Use the fixed G3 guidance policy')
        if template_T is not None and template_T!=self.T:raise ValueError('Use the configured response template')
        if model is not None and (not hasattr(model,'name') or not callable(getattr(model,'complete',None))):
            raise TypeError('model must expose name and complete(messages, sampling, seed)')

    def guidance(self,x):
        p=x.get('package',x)
        ir=p.get('canonical_ir') or canonical.build_canonical_ir(p['instance'])
        # Guidance is computed from question relations, never the optimal schedule.
        return guidance.build_private_guidance(ir,strength=self.P_a,question_record=p['question_record'],
                                               compiler_focus=p['instance']['compiler_focus'])['content']

    def make_messages(self,x):
        p=x.get('package',x)
        if p['question']!=p['question_record']['question']:raise ValueError('Public question consumers disagree')
        plain=self.T['user'].replace('{question}',p['question'])
        return {c:[{'role':'system','content':self.T['system']},{'role':'user','content':text}]
                for c,text in [('no_aux',plain),('aux',plain+'\n\n'+self.guidance(p))]}

    def render_instance(self,specification):
        if self.M is None:raise ValueError('Rendering requires a model client')
        spec=copy.deepcopy(specification)
        if spec['domain']!='jobshop' or spec['model']!=self.M.name:raise ValueError('Specification domain/model mismatch')
        controls={k:v for k,v in spec['controls'].items() if k!='expression_profile'}
        allowed={'difficulty','conflict_mode','compiler_focus','guidance_strength','identity_profile_id','surface_ordinal'}
        if set(controls)-allowed:raise ValueError('Unsupported generation controls for the fixed protocol')
        if spec['level']!=controls['difficulty'] or spec['level'] not in self.config['levels']:
            raise ValueError('Level and difficulty disagree')
        if controls.get('guidance_strength','G3')!='G3':raise ValueError('Generation requires G3')
        if controls.get('identity_profile_id','I0_canonical_zero_based')!='I0_canonical_zero_based':
            raise ValueError('Use zero-based operation identity')
        controls['guidance_strength']='G3';controls['identity_profile_id']='I0_canonical_zero_based'
        profile=spec['controls'].get('expression_profile','original')
        if profile not in ('original','business','clarified'):raise ValueError('Unknown expression profile')
        if profile!='original' and controls['conflict_mode']!='P5_machine_groups':
            raise ValueError('Business/clarified surfaces require machine-group mode')
        with protected.registry_scope(self.registry):
            p=core.build_generation_package(seed=spec['seed'],**controls)
            p['execution_timeout']=self.config['execution_timeout']
            expected_hash=math_hash(p);error=None
            for attempt in range(self.config['rewrite_attempts']):
                messages=postprocess.build_sirl_messages(p['question_record'],p['rewrite_plan']['style_profile'],
                    attempt_index=attempt,previous_failures=[error] if error else None)
                raw=self.M.complete(messages,copy.deepcopy(self.config['rewrite_sampling']),spec['seed']+attempt*13)
                check=postprocess.validate_shell_bundle(postprocess.extract_shell_bundle(raw),p['question_record'])
                if not check['valid']:
                    error=str(check);continue
                try:
                    updated=core.apply_model_rewrite_to_package(p,[{'status':'completed','raw_text':raw}])
                    if math_hash(updated)!=expected_hash:raise AssertionError('Mathematics changed')
                    p=updated;break
                except (ValueError,AssertionError) as exc:error=str(exc)
            else:raise ValueError('No valid model language shell within fixed rewrite budget: '+str(error))
        if profile!='original':
            text,audit=surfaces.render(p,profile)
            p['question']=text;p['question_record']['question']=text
            p['surface_audit']=dict(audit,public_text_consumers_synchronized=True)
            if math_hash(p)!=expected_hash:raise AssertionError('Mathematics changed')
        return dict(status='prepared',id=spec['id'],domain='jobshop',level=spec['level'],split=spec['split'],
                    spec=spec,package=p,math_sha256=expected_hash,question_sha256=digest(p['question']),messages=self.make_messages(p))

    def solve(self,x):
        p=x.get('package',x)
        return solver.solve_instance(p.get('instance',p))

    def verify(self,x,y,a=None,*,condition='aux',seed=42,model_name=None):
        if x['domain']!='jobshop' or condition not in ('no_aux','aux'):raise ValueError('Invalid task or condition')
        p=x['package'];expected=float(p['oracle']['objective_value'])
        if a is not None and float(a['objective_value'] if isinstance(a,dict) else a)!=expected:
            raise ValueError('Reference does not match the instance oracle')
        processed,repairs=numerical.apply_numeric_safety_repair(y)
        details=validate.validate_sft_response(p['question'],processed,p['instance'],oracle=p['oracle'],
                    execute_code=True,timeout=self.config['execution_timeout'],tolerance=self.config['objective_tolerance'],
                    question_record=p['question_record'])
        structured=bool(details.get('strict_correct'))
        raw=raw_execution.grade(y,expected,self.config['execution_timeout'])
        return dict(status='validated',question_id=x['id'],domain='jobshop',level=x['level'],
                    model=model_name or (self.M.name if self.M else 'unspecified'),condition=condition,seed=seed,
                    strict_accepted=structured,structured_accepted=structured,raw_accepted=raw['accepted'],
                    accepted=bool(structured and raw['accepted']),response=y,raw_execution=raw,
                    raw_response_sha256=digest(y),postprocessing_repairs=repairs,validation=json_safe(details))

    def collect_verify_response(self,x,*,condition='aux',seed=42):
        if self.M is None:raise ValueError('A model client is required')
        if condition not in ('no_aux','aux'):raise ValueError('Invalid condition')
        y=self.M.complete(self.make_messages(x)[condition],copy.deepcopy(self.config['sampling']),seed)
        return self.verify(x,y,condition=condition,seed=seed)

    def generate_instance(self,seed,n,p=None):
        if p is None or n<0 or len(p)!=n:raise ValueError('Provide n candidate specifications in p')
        result=[];self.last_generation_audit=[]
        for spec in p:
            x=self.render_instance(spec);v=self.collect_verify_response(x,seed=seed)
            self.last_generation_audit.append({'instance':x,'validation':v})
            if v['accepted']:result.append((x,v['response'],copy.deepcopy(x['package']['oracle'])))
        return result

    capability_estimation=estimate

    @staticmethod
    def export_fixed_pool(rows):
        if any(x['domain']!='jobshop' for x in rows):raise ValueError('Expected Job-shop rows')
        return copy.deepcopy(rows)
