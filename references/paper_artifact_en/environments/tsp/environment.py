"""Standalone TSP generation, reference solving, verification and DEV feedback."""
from __future__ import annotations

import asyncio
import copy
import hashlib
import json
from pathlib import Path
import re
import sys
from datetime import datetime, timezone

try:
    from . import core, execution, raw_execution
except ImportError:
    import core, execution, raw_execution

ROOT = Path(__file__).resolve().parent


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(',', ':')).encode()).hexdigest()


def stamp():
    return datetime.now(timezone.utc).isoformat()


def json_object(text):
    for match in re.finditer(r'\{', text):
        try:
            value, _ = json.JSONDecoder().raw_decode(text[match.start():])
            if isinstance(value, dict):
                return value
        except ValueError:
            continue
    raise ValueError('No JSON object in model response')


class TSPEnv:
    """Model-assisted symmetric TSP environment, N4/N5/N6, fixed G3 guidance.

    Model clients expose name and complete(messages, sampling, seed).
    test_set_B is the paired 36-instance DEV used for capability feedback.
    """

    def __init__(self, model, aux_prompt_P=None, test_set_B=None, template_T=None):
        self.config = json.loads((ROOT / 'config.json').read_text(encoding='utf-8'))
        self.M = model
        self.P_a = self.config['guidance']
        self.T = {key: self.config[key] for key in ('system', 'user')}
        self.B = copy.deepcopy(test_set_B)
        if aux_prompt_P is not None and aux_prompt_P != self.P_a:
            raise ValueError('Use the structural guidance specified in config.json')
        if template_T is not None and template_T != self.T:
            raise ValueError('Use the response template specified in config.json')
        if model is not None and (not hasattr(model, 'name') or not callable(getattr(model, 'complete', None))):
            raise TypeError('model must expose name and complete(messages, sampling, seed)')
        self.last_generation_audit = []

    def guidance(self, instance):
        p = instance.get('package', instance)
        return self.P_a.format(city_count=p['canonical_ir']['city_count'])

    def make_messages(self, instance):
        p = instance.get('package', instance)
        return {condition: execution.make_messages(p['question'], guidance, self.T['system'], self.T['user'])
                for condition, guidance in [('no_aux', ''), ('aux', self.guidance(p))]}

    def render_instance(self, specification):
        """Generate coefficients and a validated, model-written neutral context.

        spec: id, domain='tsp', level=N4/N5/N6, split, seed, controls={'n':...}, model.
        Mathematical parameters and relation statements are never model-edited.
        """
        if self.M is None:
            raise ValueError('Rendering requires a model client for context generation')
        spec = copy.deepcopy(specification)
        if spec['domain'] != 'tsp' or spec['model'] != self.M.name:
            raise ValueError('Specification domain/model mismatch')
        controls = {k: v for k, v in spec['controls'].items() if k != 'expression_profile'}
        if spec['level'] != f"N{controls['n']}":
            raise ValueError('Level and city count disagree')
        package = core.generate_instance(seed=spec['seed'], **controls)
        math_hash = digest({'domain': 'tsp', 'mathematics': package['canonical_ir']['matrix']})
        prompt = [
            {'role': 'system', 'content': 'Return only valid JSON with a single key named context. Its value must be a complete English sentence introducing a delivery organization. Do not describe actual movements, endpoints, clocks, quantities, constraints, or a solution. Do not use digits. Example format: {"context":"A local retailer is planning routine deliveries."}'},
            {'role': 'user', 'content': 'Write a different neutral organizational background sentence, in the required JSON format.'},
        ]
        for attempt in range(self.config['rewrite_attempts']):
            raw = self.M.complete(copy.deepcopy(prompt), copy.deepcopy(self.config['rewrite_sampling']),
                                  spec['seed'] + attempt * 13)
            try:
                context = json_object(raw)['context']
                assert 12 < len(context) < 220 and re.fullmatch(r"[A-Za-z ,.';-]+", context)
                assert not re.search(r'\b(must|only|each|every|once|twice|maximum|minimum|shortest|optimal|directed|undirected|constraint|gurobi|binary)\b', context, re.I)
                package['question'] = context + '\n\n' + package['question']
                package['rewrite'] = {'provenance': 'small_model', 'context': context}
                break
            except (ValueError, KeyError, AssertionError):
                prompt += [
                    {'role': 'assistant', 'content': raw},
                    {'role': 'user', 'content': 'That response was rejected. Return a JSON object, not a quoted string or label. The context must be a full alphabetic English sentence about an organization. No numbers or route requirements. Use the example format.'},
                ]
        else:
            raise ValueError('TSP context rewrite rejected')
        return dict(status='prepared', id=spec['id'], domain='tsp', level=spec['level'],
                    split=spec['split'], spec=spec, package=package, math_sha256=math_hash,
                    question_sha256=digest(package['question']), messages=self.make_messages(package),
                    prepared_at=stamp())

    def solve(self, instance):
        """Exact Hamiltonian cycle by enumeration; city zero fixes rotation."""
        package = instance.get('package', instance)
        ir = package.get('canonical_ir', package)
        return core.solve_tsp_exact(ir['matrix'])

    def _has_lower_cost_subtour(self, instance):
        ir = instance.get('package', instance)['canonical_ir']
        return len(ir['cycle_cover_oracle']['cycles']) >= 2 and .02 <= ir['relative_subtour_gap'] <= .62

    def verify(self, x, y, a=None, *, condition='aux', seed=42, model_name=None):
        """Joint acceptance: objective execution AND MTZ-oriented structural audit.

        This executes Python. It is not an adversarial-code security sandbox.
        """
        if x['domain'] != 'tsp' or condition not in ('no_aux', 'aux'):
            raise ValueError('Invalid task or condition')
        payload = x['package']
        if a is not None:
            value = a['objective'] if isinstance(a, dict) else a
            if float(value) != float(payload['answer']):
                raise ValueError('Reference does not match the instance oracle')
        tags = execution.tag_status(y)
        code = execution.extract_code(y)
        run, objective, stats = None, None, None
        if code:
            instrumented, _, _ = execution.instrument(code)
            run = asyncio.run(execution.execute(instrumented, Path(sys.executable),
                                                 self.config['execution_timeout'], asyncio.Semaphore(1)))
            objective = execution.extract_objective(run['stdout'])
            stats = execution.extract_marker(run['stdout'], '__TSP_MODEL_STATS__')
        tolerance = self.config['objective_tolerance']
        status = execution.classify(None, code, run, objective, float(payload['answer']), tolerance)
        relation = execution.relation_audit(payload, y, code, stats)
        cues = ('[private answer-free', 'private assistance', 'oracle objective', 'optimal value supplied')
        cover = payload.get('cycle_cover_objective', payload['canonical_ir']['cycle_cover_oracle']['objective'])
        cover_hit = objective is not None and execution.correct(float(cover), objective, tolerance)
        exposing = bool(payload.get('subtour_exposing', payload.get('metadata', {}).get('subtour_exposing', True)))
        gates = dict(private_cues_absent=not any(cue in y.lower() for cue in cues),
                     cycle_cover_hit_rejected_when_subtour_exposing=not (cover_hit and exposing),
                     relation_audit_passed=relation['passed'] is True)
        structured = bool(status == 'correct' and all(tags.values()) and all(gates.values()))
        details = dict(status=status, tags=tags, execution=run, objective=objective,
                       relation=relation, source_curation_gates=gates)
        raw = raw_execution.grade(y, float(payload['answer']), self.config['execution_timeout'])
        model = model_name or (self.M.name if self.M is not None else 'unspecified')
        return dict(status='validated', question_id=x['id'], domain='tsp', level=x['level'],
                    model=model, condition=condition, seed=seed, strict_accepted=structured,
                    structured_accepted=structured, raw_accepted=raw['accepted'],
                    accepted=bool(structured and raw['accepted']), response=y, raw_execution=raw,
                    raw_response_sha256=digest(y), postprocessing_repairs=[], validation=details,
                    binary_validation_logs=[], finished_at=stamp())

    def collect_verify_response(self, x, *, condition='aux', seed=42):
        if self.M is None:
            raise ValueError('A model client is required')
        y = self.M.complete(self.make_messages(x)[condition], copy.deepcopy(self.config['sampling']), seed)
        return self.verify(x, y, condition=condition, seed=seed)

    def generate_instance(self, seed, n, p=None):
        """Collect n planned candidates and retain jointly accepted responses.

        p is an explicit ordered specification list. Quota allocation, replacement,
        protected-set exclusion and SFT token filtering are controller operations.
        Candidate count n is not a guarantee of n accepted training examples.
        """
        if p is None or n < 0 or len(p) != n:
            raise ValueError('Provide n candidate specifications in p')
        result = []
        self.last_generation_audit = []
        for spec in p:
            if set(spec['controls']) - {'n', 'expression_profile'}:
                raise ValueError('Batch collection uses the default positive-gap protocol')
            x = self.render_instance(spec)
            if not self._has_lower_cost_subtour(x):
                raise AssertionError('Candidate failed the positive-gap protocol')
            v = self.collect_verify_response(x, seed=seed)
            self.last_generation_audit.append({'instance': x, 'validation': v})
            if v['accepted']:
                result.append((x, v['response'], self.solve(x)))
        return result

    def capability_estimation(self, records=None):
        """Fixed paired DEV feedback: plain execution rate and assisted joint rate."""
        if self.B is None:
            raise ValueError('Provide the 36-item fixed TSP DEV')
        ids = {x['id']: x for x in self.B}
        levels = self.config['levels']
        if len(self.B) != 36 or len(ids) != 36 or any(x['domain'] != 'tsp' for x in self.B):
            raise ValueError('DEV must contain 36 distinct TSP instances')
        if any(sum(x['level'] == level for x in self.B) != 12 for level in levels):
            raise ValueError('DEV must contain 12 instances per level')
        if records is None:
            records = [self.collect_verify_response(x, condition=c, seed=42)
                       for x in self.B for c in ('no_aux', 'aux')]
        keys = {(v['question_id'], v['condition']) for v in records}
        if len(records) != 72 or keys != {(i, c) for i in ids for c in ('no_aux', 'aux')}:
            raise ValueError('Expected exactly 72 paired DEV observations')
        models = {v['model'] for v in records}
        if len(models) != 1 or (self.M is not None and models != {self.M.name}):
            raise ValueError('DEV observations must use one model')
        for v in records:
            if (v['domain'] != 'tsp' or v['status'] != 'validated' or v['seed'] != 42
                    or v['level'] != ids[v['question_id']]['level']):
                raise ValueError('Observation identity/level/seed mismatch')
        by_level = {}
        for level in levels:
            no = [v for v in records if v['level'] == level and v['condition'] == 'no_aux']
            aux = [v for v in records if v['level'] == level and v['condition'] == 'aux']
            a = sum(v['raw_accepted'] for v in no)
            b = sum(v['accepted'] for v in aux)
            by_level[level] = dict(n=12, raw_correct=a, aux_correct=b, raw_p1=a/12,
                                   aux_p1=b/12, no_aux_joint_p1=sum(v['accepted'] for v in no)/12)
        return dict(by_level=by_level,
                    raw_p1=sum(v['raw_p1'] for v in by_level.values())/len(by_level),
                    aux_p1=sum(v['aux_p1'] for v in by_level.values())/len(by_level))

    @staticmethod
    def export_fixed_pool(rows):
        if any(row['domain'] != 'tsp' for row in rows):
            raise ValueError('Expected TSP training rows')
        return copy.deepcopy(rows)
