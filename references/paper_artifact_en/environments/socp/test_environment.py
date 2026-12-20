"""Synthetic unit/integration tests with actual solver execution; no model results."""
import copy
import json
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

from environment import SOCPEnv,math_hash
from implementation import canonical,generator,guidance,renderer,solver,validate,protected
from implementation.common import sha256_text,stable_json,numeric_sequence,normalized_surface
import examples
import raw_execution

ROOT=Path(__file__).resolve().parent

class EnvironmentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spec=examples.specification();cls.row=examples.instance()
        cls.dev=examples.dev_set();cls.registry=examples.test_registry()
        cls.env=SOCPEnv(None,protected_registry=cls.registry)
        cls.response=examples.program(cls.row)

    def test_shape_table_and_determinism(self):
        for level,(n,e,k) in generator.SHAPES.items():
            a=generator._raw_instance(123,level,'free_t_squared','end_to_end')
            b=generator._raw_instance(123,level,'free_t_squared','end_to_end')
            self.assertEqual(a,b);self.assertEqual((a['n'],len(a['A_eq']),len(a['cones'])),(n,e,k))
            self.assertTrue(canonical.validate_ir(a)['valid'])

    def test_generation_and_reference_all_levels(self):
        for level in generator.SHAPES:
            x=generator.generate_instance(100001,level,'free_t_squared')
            self.assertGreaterEqual(x['oracle']['semantic_objective_gap'],.05)
            a=solver.solve(x,standard_convex=True)
            self.assertTrue(raw_execution.objective_matches(x['oracle']['canonical_standard_socp']['objective'],a['objective'],1e-4))
            for cone in a['cones']:
                self.assertGreaterEqual(cone['t'],-1e-6)
                self.assertLessEqual(sum(v*v for v in cone['y'])-cone['t']**2,1e-4)

    def test_generation_variants(self):
        for variant in canonical.SEMANTIC_VARIANTS:
            x=generator.generate_instance(123,'D1',variant)
            self.assertEqual(x['semantic_variant'],variant)
            self.assertIn('Interpret the complete statement',renderer.render_question(x))

    def test_generation_budget_exhaustion(self):
        with self.assertRaisesRegex(RuntimeError,'after 1 tries'):
            generator.generate_instance(123,'D1','free_t_squared',minimum_semantic_gap=1e9,max_tries=1)

    def test_invalid_ir_and_parameters(self):
        for controls in [('bad','free_t_squared','end_to_end'),('D1','bad','end_to_end'),('D1','free_t_squared','bad')]:
            with self.assertRaises((ValueError,AssertionError)):generator.generate_instance(1,*controls)
        x=copy.deepcopy(self.row['package']['instance']);x['c']=[]
        self.assertFalse(canonical.validate_ir(x)['valid'])

    def test_render_math_unchanged_and_repeatable(self):
        a=SOCPEnv(examples.ScriptedModel([json.dumps(examples.SHELLS)]),protected_registry=self.registry).render_instance(self.spec)
        b=SOCPEnv(examples.ScriptedModel([json.dumps(examples.SHELLS)]),protected_registry=self.registry).render_instance(self.spec)
        self.assertEqual(a,b);self.assertEqual(a['math_sha256'],math_hash(self.row['package']))
        self.assertEqual(a['package']['instance'],self.row['package']['instance'])

    def test_shell_rejections(self):
        for shells in (None,{},renderer.DEFAULT_SHELLS,{**examples.SHELLS,'background':'The answer is 42 so use this value.'},
                       {**examples.SHELLS,'background':examples.SHELLS['variable_transition']}):
            self.assertFalse(renderer.validate_rewrite_shells(shells)['valid'])

    def test_rewrite_retry(self):
        model=examples.ScriptedModel(['{}',json.dumps(examples.SHELLS)])
        env=SOCPEnv(model,protected_registry=self.registry);env.render_instance(self.spec)
        self.assertEqual([c['seed'] for c in model.calls],[self.spec['seed'],self.spec['seed']+13])
        self.assertEqual(len(model.calls[1]['messages']),4)
        self.assertEqual(model.calls[0]['max_tokens'],1024)

    def test_rewrite_budget(self):
        model=examples.ScriptedModel(['{}','{}'])
        with self.assertRaisesRegex(ValueError,'rewrite budget'):
            SOCPEnv(model,protected_registry=self.registry).render_instance(self.spec)
        self.assertEqual(len(model.calls),2)

    def test_identity_and_registry_required(self):
        with self.assertRaisesRegex(ValueError,'protected_registry'):
            SOCPEnv(examples.ScriptedModel([])).render_instance(self.spec)
        with self.assertRaisesRegex(ValueError,'protected_registry'):SOCPEnv(None).verify(self.row,self.response)
        for key,value in [('domain','tsp'),('model','different'),('level','D4')]:
            s=copy.deepcopy(self.spec);s[key]=value
            with self.assertRaises(ValueError):
                SOCPEnv(examples.ScriptedModel([]),protected_registry=self.registry).render_instance(s)

    def test_guidance_template_and_routing(self):
        self.assertEqual(self.env.guidance(self.row),self.env.config['guidance'])
        x=copy.deepcopy(self.row['package']['instance'])
        for variant in canonical.SEMANTIC_VARIANTS:
            for focus in canonical.MODELING_FOCUSES:
                x.update(semantic_variant=variant,modeling_focus=focus)
                text=self.env.guidance({'instance':x})
                self.assertEqual(text,guidance.guidance(x,'G2'))
                self.assertNotIn(str(x['oracle']['canonical_standard_socp']['objective']),text)
        with self.assertRaises(ValueError):SOCPEnv(None,aux_prompt_P='changed')
        with self.assertRaises(ValueError):SOCPEnv(None,template_T={})

    def test_dev_questions_and_messages(self):
        self.assertEqual(len(self.dev),48)
        for level in ('D1','D2','D3','D4'):self.assertEqual(sum(x['level']==level for x in self.dev),12)
        for x in self.dev:
            messages=self.env.make_messages(x)
            self.assertEqual(messages['aux'][0],messages['no_aux'][0])
            self.assertIn(x['package']['question'],messages['no_aux'][1]['content'])
            self.assertNotIn('canonical_standard_socp',messages['aux'][1]['content'])
            self.assertNotIn('model',x)
            self.assertNotIn('response',x)

    def test_solve_all_dev(self):
        for x in self.dev:
            a=self.env.solve(x)
            expected=x['package']['instance']['oracle']['canonical_standard_socp']['objective']
            self.assertTrue(raw_execution.objective_matches(expected,a['objective'],1e-4),x['id'])

    def test_joint_verification(self):
        v=self.env.verify(self.row,self.response)
        self.assertTrue(v['strict_accepted']);self.assertTrue(v['structured_accepted'])
        self.assertTrue(v['raw_accepted']);self.assertTrue(v['accepted'])
        self.assertEqual(v['response'],self.response);self.assertEqual(v['postprocessing_repairs'],[])

    def test_verify_all_difficulties(self):
        for level in generator.SHAPES:
            x=next(x for x in self.dev if x['level']==level)
            v=self.env.verify(x,examples.program(x))
            self.assertTrue(v['accepted'],(level,v['validation']))

    def test_verify_all_semantic_variants(self):
        for variant in canonical.SEMANTIC_VARIANTS:
            x=copy.deepcopy(self.row)
            x['package']['instance']['semantic_variant']=variant
            x['package']['question']=renderer.render_question(x['package']['instance'],examples.SHELLS)
            self.assertTrue(self.env.verify(x,examples.program(x))['strict_accepted'],variant)

    def test_equivalent_affine_rearrangement(self):
        y=self.response.replace(
            'y[j] == gp.quicksum(cone["B"][j][i] * x[i] for i in range(n)) + cone["d"][j]',
            'y[j] - gp.quicksum(cone["B"][j][i] * x[i] for i in range(n)) == cone["d"][j]')
        self.assertNotEqual(y,self.response)
        self.assertTrue(self.env.verify(self.row,y)['accepted'])

    def test_plain_and_aux_same_verifier(self):
        plain=self.env.verify(self.row,self.response,condition='no_aux')
        aux=self.env.verify(self.row,self.response,condition='aux')
        for key in ('strict_accepted','structured_accepted','raw_accepted','accepted'):
            self.assertEqual(plain[key],aux[key])

    def test_semantic_prose_is_diagnostic(self):
        # Remove prose AND avoid semantic regex in code without changing domains.
        code=validate.extract_code(self.response).replace('lb=0.0','lb=float(False)')
        y='<think>Build the given model.</think><model>Use all the printed relations.</model><python>'+code+'</python>'
        v=self.env.verify(self.row,y)
        self.assertFalse(v['strict_accepted']);self.assertTrue(v['accepted'])
        self.assertFalse(v['validation']['gates']['semantic_explanation_present'])

    def test_missing_tags(self):
        code=validate.extract_code(self.response)
        v=self.env.verify(self.row,'```python\n'+code+'\n```')
        self.assertTrue(v['raw_accepted']);self.assertFalse(v['accepted'])

    def test_wrong_domain_rejected(self):
        # Finite bounds can leave the optimum unchanged but violate the audit.
        v=self.env.verify(self.row,self.response.replace('lb=-GRB.INFINITY','lb=-100.0'))
        self.assertTrue(v['raw_accepted']);self.assertFalse(v['accepted'])
        self.assertFalse(v['validation']['gates']['primary_domain_unrestricted'])

    def test_structure_size_rejected(self):
        y=self.response.replace('model.optimize()','model.addVar(name="extra")\nmodel.optimize()')
        v=self.env.verify(self.row,y)
        self.assertTrue(v['raw_accepted']);self.assertFalse(v['accepted'])
        self.assertFalse(v['validation']['gates']['variable_count_matches'])

    def test_threshold_and_literal_double_cone_rejected(self):
        y=self.response.replace('lb=0.0','lb=-GRB.INFINITY').replace('model.optimize()','model.Params.NonConvex = 2\nmodel.optimize()')
        v=self.env.verify(self.row,y)
        self.assertFalse(v['accepted']);self.assertFalse(v['validation']['gates']['threshold_domain_enforced'])
        self.assertFalse(v['validation']['gates']['objective_matches'])

    def test_reference_mismatch_and_tolerance(self):
        with self.assertRaises(ValueError):self.env.verify(self.row,self.response,123456)
        expected=10.0
        self.assertTrue(raw_execution.objective_matches(expected,expected+.00099,1e-4))
        self.assertFalse(raw_execution.objective_matches(expected,expected+.00101,1e-4))

    def test_no_code_syntax_and_missing_optimize(self):
        for y,status in [('no code','code_not_extracted'),('<python>bad syntax ?</python>','syntax_error'),
                         ('<python>print(1)</python>','optimize_not_found')]:
            v=self.env.verify(self.row,y)
            self.assertFalse(v['accepted']);self.assertEqual(v['validation']['status'],status)

    def test_hardcoded_reference_not_accepted(self):
        obj=self.row['package']['instance']['oracle']['canonical_standard_socp']['objective']
        y=f'<think>Answer.</think><model>Answer.</model><python>print("Just print the best solution:", {obj!r})</python>'
        v=self.env.verify(self.row,y)
        self.assertTrue(v['raw_accepted']);self.assertFalse(v['accepted'])

    def test_execution_timeout(self):
        env=SOCPEnv(None,protected_registry=self.registry);env.config['execution_timeout']=.1
        y=self.response.replace('model.optimize()','while True: pass\nmodel.optimize()')
        v=env.verify(self.row,y)
        self.assertEqual(v['validation']['status'],'execution_timeout');self.assertFalse(v['accepted'])

    def test_registry_hash_gates(self):
        q=self.row['package']['question'];r=self.response
        values={'protected_question_sha256':sha256_text(q),
                'protected_normalized_surface_sha256':sha256_text(normalized_surface(q)),
                'protected_numeric_sequence_sha256':sha256_text(stable_json(numeric_sequence(q))),
                'protected_artifact_sha256':sha256_text(r)}
        for key,value in values.items():
            registry=examples.test_registry();registry[key]=[value]
            self.assertFalse(protected.leakage_report(q,r,registry)['all_quality_gates_pass'])
        registry=examples.test_registry();registry['protected_artifact_sha256']=[sha256_text(r)]
        self.assertFalse(SOCPEnv(None,protected_registry=registry).verify(self.row,r)['accepted'])

    def test_registry_rejects_rewritten_question(self):
        registry=examples.test_registry();registry['protected_question_sha256']=[sha256_text(self.row['package']['question'])]
        model=examples.ScriptedModel([json.dumps(examples.SHELLS)]*2)
        with self.assertRaises(ValueError):SOCPEnv(model,protected_registry=registry).render_instance(self.spec)

    def test_registry_builder(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'protected_questions.jsonl'
            p.write_text(json.dumps({'en_question':'Synthetic test question with number 17.'})+'\n')
            registry=protected.build_registry(p)
            self.assertEqual(registry['protected_row_count'],1)
            self.assertFalse(protected.leakage_report('Synthetic test question with number 17.','',registry)['all_quality_gates_pass'])

    def test_collect_exact_payload(self):
        model=examples.ScriptedModel([self.response]);env=SOCPEnv(model,protected_registry=self.registry)
        self.assertTrue(env.collect_verify_response(self.row)['accepted'])
        self.assertEqual(model.calls,[dict(model=examples.MODEL,messages=env.make_messages(self.row)['aux'],seed=42,**env.config['sampling'])])

    def test_generate_accept_reject_and_quota(self):
        for response,count in ((self.response,1),('no code',0)):
            env=SOCPEnv(examples.ScriptedModel([json.dumps(examples.SHELLS),response]),protected_registry=self.registry)
            self.assertEqual(len(env.generate_instance(42,1,[self.spec])),count)
            self.assertEqual(len(env.last_generation_audit),1)
        with self.assertRaises(ValueError):self.env.generate_instance(42,1,[])

    def test_pool_copy(self):
        rows=[{'domain':'socp','messages':[{'content':'unchanged'}]}]
        copied=self.env.export_fixed_pool(rows);copied[0]['messages'][0]['content']='changed'
        self.assertEqual(rows[0]['messages'][0]['content'],'unchanged')
        with self.assertRaises(ValueError):self.env.export_fixed_pool([{'domain':'tsp'}])

    def test_analytic_statistics(self):
        got=SOCPEnv(None,test_set_B=self.dev).capability_estimation(examples.observations())
        for cell in got['by_level'].values():
            self.assertEqual(cell,dict(n=12,raw_correct=6,aux_correct=9,raw_p1=.5,aux_p1=.75,no_aux_joint_p1=.25))
        self.assertEqual(got['raw_p1'],.5);self.assertEqual(got['aux_p1'],.75)

    def test_probe_identity_pairing_collection(self):
        records=examples.observations();env=SOCPEnv(examples.ScriptedModel([]),test_set_B=self.dev)
        expected=env.capability_estimation(records)
        lookup={(v['question_id'],v['condition']):v for v in records}
        with patch.object(env,'collect_verify_response',side_effect=lambda x,condition,seed:lookup[x['id'],condition]) as fn:
            self.assertEqual(env.capability_estimation(),expected);self.assertEqual(fn.call_count,96)
        for key,value in [('seed',43),('level','D4'),('model','different')]:
            bad=copy.deepcopy(records);bad[0][key]=value
            with self.assertRaises(ValueError):env.capability_estimation(bad)
        with self.assertRaises(ValueError):env.capability_estimation(records[:-1])
        with self.assertRaises(ValueError):SOCPEnv(None,test_set_B=self.dev[:-1]).capability_estimation(records)

    def test_probe_cli_no_synthetic_fallback(self):
        r=subprocess.run([sys.executable,str(ROOT/'run.py'),'probe'],capture_output=True,text=True,timeout=30)
        self.assertEqual(r.returncode,2);self.assertIn('probe requires',r.stderr)

    def test_http_generate_cli(self):
        calls=[];responses=iter([json.dumps(examples.SHELLS),self.response])
        class Handler(BaseHTTPRequestHandler):
            def log_message(self,*args):pass
            def do_POST(self):
                payload=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                calls.append(payload)
                body=json.dumps({'model':payload['model'],'choices':[{'message':{'content':next(responses)}}]}).encode()
                self.send_response(200);self.send_header('Content-Type','application/json');self.end_headers();self.wfile.write(body)
        server=ThreadingHTTPServer(('127.0.0.1',0),Handler);thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                out=Path(tmp)/'generated.json';registry=Path(tmp)/'registry.json';registry.write_text(json.dumps(self.registry))
                r=subprocess.run([sys.executable,str(ROOT/'run.py'),'generate','--base-url',f'http://127.0.0.1:{server.server_port}',
                    '--model',examples.MODEL,'--registry',str(registry),'--output',str(out)],cwd=tmp,capture_output=True,text=True,timeout=180)
                self.assertEqual(r.returncode,0,r.stderr);self.assertEqual(json.loads(out.read_text())['accepted_count'],1)
                self.assertEqual(len(calls),2)
                self.assertEqual(calls[1],dict(model=examples.MODEL,messages=self.env.make_messages(self.row)['aux'],seed=42,**self.env.config['sampling']))
        finally:
            server.shutdown();server.server_close();thread.join()

if __name__=='__main__':unittest.main(verbosity=2)
