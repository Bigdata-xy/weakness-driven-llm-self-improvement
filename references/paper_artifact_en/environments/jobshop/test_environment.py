"""Standalone functional tests with handwritten programs and synthetic labels."""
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

from environment import JobShopEnv,math_hash
from implementation import canonical,generator,guidance,postprocess,protected,reference,validate
from registry import build_registry
import examples
import numerical
import raw_execution
import surfaces

ROOT=Path(__file__).resolve().parent

class EnvironmentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.row=examples.instance();cls.spec=examples.specification()
        cls.env=JobShopEnv(None);cls.response=examples.program(cls.row)
        cls.dev=examples.dev_set();cls.registry=examples.test_registry()

    def test_deterministic_generation_all_levels(self):
        for level in generator.DIFFICULTIES:
            s=examples.specification(level)
            args={k:v for k,v in s['controls'].items() if k in ('difficulty','conflict_mode','compiler_focus')}
            a=generator.generate_instance(seed=100001,**args)
            self.assertEqual(a,generator.generate_instance(seed=100001,**args))
            self.assertTrue(validate.validate_instance(a)['valid'],level)

    def test_all_defect_families(self):
        for focus,d in generator.compiler_focus_catalog()['focuses'].items():
            level=d['allowed_difficulties'][0]
            x=generator.generate_instance(123,level,conflict_mode='P5_machine_groups',compiler_focus=focus)
            self.assertTrue(validate.validate_instance(x)['valid'],focus)
            ir=canonical.build_canonical_ir(x)
            if focus in ('F0_precedence_only_negative_control','F5_makespan_completion'):
                self.assertEqual(len(ir['conflict_pairs']),0)

    def test_explicit_pair_generation(self):
        x=generator.generate_instance(123,'D2',conflict_mode='P4_narrative_pairs',compiler_focus='F3_directional_disjunction_lags')
        self.assertTrue(validate.validate_instance(x)['valid'])
        self.assertEqual(x['machine_count'],0)
        self.assertTrue(x['explicit_conflict_pairs'])

    def test_dev_instance_hash_consistency(self):
        for row in self.dev:
            with self.subTest(instance=row['id']):
                package = row['package']
                instance = package['instance']
                digest = canonical.build_canonical_ir(instance)['parameter_sha256']
                self.assertEqual(instance['metadata']['parameter_sha256'], digest)
                self.assertEqual(package['oracle']['parameter_sha256'], digest)
                self.assertEqual(package['oracle']['instance_id'], instance['instance_id'])
                self.assertTrue(instance['instance_id'].endswith(digest[:12]))

    def test_wide_unit_topology(self):
        topologies=set()
        for seed in range(12):
            x=generator.generate_instance(seed,'D4',conflict_mode='P5_machine_groups',compiler_focus='F4_operation_key_consistency')
            self.assertTrue(all(len(j['operations'])==2 for j in x['jobs']))
            self.assertTrue(all(o['processing_time']==1 for j in x['jobs'] for o in j['operations']))
            ir=canonical.build_canonical_ir(x)
            topologies.add(tuple((p['first'],p['second']) for p in ir['conflict_pairs']))
        self.assertGreater(len(topologies),1)

    def test_invalid_controls(self):
        for s in (examples.specification('bad'),examples.specification(focus='bad')):
            with self.assertRaises(ValueError):JobShopEnv(examples.ScriptedModel([]),protected_registry=self.registry).render_instance(s)
        s=examples.specification(profile='business',mode='P4_narrative_pairs')
        with self.assertRaises(ValueError):JobShopEnv(examples.ScriptedModel([]),protected_registry=self.registry).render_instance(s)
        s=examples.specification();s['controls']['implementation_profile_id']='C0_scalar_conflict_ids'
        with self.assertRaisesRegex(ValueError,'Unsupported generation controls'):
            JobShopEnv(examples.ScriptedModel([]),protected_registry=self.registry).render_instance(s)

    def test_fixed_protocol_rejects_inactive_options(self):
        from implementation import guidance, renderer
        instance = self.row['package']['instance']
        ir = canonical.build_canonical_ir(instance)
        with self.assertRaises(ValueError):
            guidance.build_private_guidance(ir, strength='unsupported')
        with self.assertRaises(ValueError):
            guidance.build_private_guidance(ir, failure_mode='key_lookup_error')
        with self.assertRaises(ValueError):
            renderer.render_question(instance, exposure_level='unsupported')
        with self.assertRaises(ValueError):
            renderer.render_question(instance, identity_profile_id='unsupported')

    def test_generation_budget(self):
        with patch.object(generator,'_complexity_components',return_value={'complexity_score':-1}):
            with self.assertRaises((RuntimeError,ValueError)):generator.generate_instance(123,'D1',compiler_focus='F4_operation_key_consistency')

    def test_render_repeatable_math_preserved(self):
        a=JobShopEnv(examples.ScriptedModel([json.dumps(examples.SHELLS)]),protected_registry=self.registry).render_instance(self.spec)
        self.assertEqual(a,self.row)
        self.assertEqual(a['math_sha256'],math_hash(a['package']))
        self.assertTrue(a['package']['question_record']['rewrite']['immutable_backfill_matches'])

    def test_rewrite_budget_and_retry(self):
        model=examples.ScriptedModel(['{}',json.dumps(examples.SHELLS)])
        env=JobShopEnv(model,protected_registry=self.registry);env.render_instance(self.spec)
        self.assertEqual([c['seed'] for c in model.calls],[100001,100014])
        self.assertIn('RETRY_REQUIREMENT',model.calls[1]['messages'][-1]['content'])
        model=examples.ScriptedModel(['{}','{}'])
        with self.assertRaisesRegex(ValueError,'rewrite budget'):
            JobShopEnv(model,protected_registry=self.registry).render_instance(self.spec)
        self.assertEqual(len(model.calls),2)

    def test_shell_rejections(self):
        qr=self.row['package']['question_record']
        for bundle in (None,{},qr['rewrite_shells'],{**examples.SHELLS,'context':'The factory has 12 machines for production.'},
                       {**examples.SHELLS,'objective':'Find the sum of all costs of every job.'}):
            self.assertFalse(postprocess.validate_shell_bundle(bundle,qr)['valid'])

    def test_identity_and_registry_required(self):
        with self.assertRaisesRegex(ValueError,'protected_registry'):
            JobShopEnv(examples.ScriptedModel([])).render_instance(self.spec)
        for key,value in [('domain','tsp'),('model','different'),('level','D5')]:
            s=copy.deepcopy(self.spec);s[key]=value
            with self.assertRaises(ValueError):JobShopEnv(examples.ScriptedModel([]),protected_registry=self.registry).render_instance(s)

    def test_g3_ledger_scaffold(self):
        text=self.env.guidance(self.row)
        for fragment in ('Complete fixed-arity operation records','Complete fixed-arity precedence records',
                         'Complete fixed-arity conflict records','model.Params.IntFeasTol = 1e-9','model.optimize()'):
            self.assertIn(fragment,text)
        ir=self.row['package']['canonical_ir']
        self.assertIn(f"M = {sum(o['processing_time'] for o in ir['operations'])}",text)
        with self.assertRaises(ValueError):JobShopEnv(None,aux_prompt_P='short prompt')
        with self.assertRaises(ValueError):JobShopEnv(None,template_T={})

    def test_public_surfaces_round_trip(self):
        hashes=[]
        for profile in ('original','business','clarified'):
            s=examples.specification(profile=profile)
            x=JobShopEnv(examples.ScriptedModel([json.dumps(examples.SHELLS)]),protected_registry=self.registry).render_instance(s)
            hashes.append(x['math_sha256'])
            self.assertEqual(x['package']['question'],x['package']['question_record']['question'])
            if profile!='original':self.assertTrue(x['package']['surface_audit']['mathematical_records_round_trip_checked'])
            self.assertTrue(self.env.verify(x,examples.program(x))['accepted'])
        self.assertEqual(len(set(hashes)),1)

    def test_surface_tampering_rejected(self):
        text,_=surfaces.render(self.row['package'],'business')
        changed=text.replace('time units on machine','time units on missing',1)
        with self.assertRaises(AssertionError):surfaces.audit(changed,'business',self.row['package'])

    def test_dev_composition_and_messages(self):
        self.assertEqual(len(self.dev),72)
        for level in generator.DIFFICULTIES:self.assertEqual(sum(x['level']==level for x in self.dev),12)
        for x in self.dev:
            pair=self.env.make_messages(x)
            plain=pair['no_aux'][1]['content']
            self.assertEqual(pair['aux'][1]['content'],plain+'\n\n'+self.env.guidance(x))
            self.assertEqual(pair['no_aux'][0],pair['aux'][0])
            self.assertNotIn('oracle',plain.lower())
            self.assertNotIn('response',x)

    def test_all_dev_oracle_feasibility(self):
        for x in self.dev:
            p=x['package'];check=validate.validate_solution(p['instance'],p['oracle'])
            self.assertTrue(check['valid'],(x['id'],check))

    def test_reference_solving_all_levels(self):
        for level in generator.DIFFICULTIES:
            x=next(x for x in self.dev if x['level']==level)
            solved=self.env.solve(x)
            self.assertAlmostEqual(solved['objective_value'],x['package']['oracle']['objective_value'],places=4)
            self.assertTrue(validate.validate_solution(x['package']['instance'],solved)['valid'])

    def test_verify_all_levels(self):
        for level in generator.DIFFICULTIES:
            x=next(x for x in self.dev if x['level']==level)
            v=self.env.verify(x,examples.program(x))
            self.assertTrue(v['accepted'],(level,v['validation']['errors']))

    def test_equivalent_implementation_profiles(self):
        for profile in reference.implementation_profile_ids():
            v=self.env.verify(self.row,examples.program(self.row,profile))
            self.assertTrue(v['accepted'],(profile,v['validation']['errors']))

    def test_joint_acceptance_and_response_identity(self):
        v=self.env.verify(self.row,self.response)
        self.assertTrue(v['accepted']);self.assertTrue(v['validation']['schedule_correct'])
        self.assertTrue(v['validation']['canonical_conformant']);self.assertEqual(v['response'],self.response)
        plain=self.env.verify(self.row,self.response,condition='no_aux')
        self.assertEqual(plain['accepted'],v['accepted'])

    def test_numeric_repair_only_audit_branch(self):
        y=self.response.replace('model.Params.IntFeasTol = 1e-9','')
        fixed,repairs=numerical.apply_numeric_safety_repair(y)
        self.assertEqual(repairs,['inserted_gurobi_int_feas_tol_1e-9'])
        self.assertIn('model.Params.IntFeasTol = 1e-9',fixed)
        v=self.env.verify(self.row,y)
        self.assertEqual(v['response'],y);self.assertEqual(v['postprocessing_repairs'],repairs)
        self.assertEqual(v['accepted'],v['structured_accepted'] and v['raw_accepted'])
        with patch.object(raw_execution,'grade',return_value={'accepted':False}) as raw:
            v=self.env.verify(self.row,y)
            self.assertEqual(raw.call_args.args[0],y)
            self.assertTrue(v['structured_accepted']);self.assertFalse(v['accepted'])

    def test_extra_constraint_not_canonical(self):
        y=self.response.replace('model.optimize()','model.addConstr(0 * model.getVars()[0] <= 1)\nmodel.optimize()')
        # Model variables require update before getVars inspection.
        y=y.replace('model.addConstr(0 *','model.update()\nmodel.addConstr(0 *')
        v=self.env.verify(self.row,y)
        self.assertTrue(v['raw_accepted']);self.assertTrue(v['validation']['semantic_correct'])
        self.assertFalse(v['validation']['canonical_conformant']);self.assertFalse(v['accepted'])

    def test_schedule_constraint_checks(self):
        ir=self.row['package']['canonical_ir'];starts=self.row['package']['oracle']['start_times'];obj=self.row['package']['oracle']['objective_value']
        self.assertEqual(validate._schedule_checks(ir,starts,obj,1e-4),[])
        bad={k:0.0 for k in starts}
        errors=validate._schedule_checks(ir,bad,obj,1e-4)
        self.assertTrue(any('precedence violation' in s for s in errors))
        self.assertTrue(any('conflict-pair overlap' in s for s in errors))
        self.assertTrue(validate._schedule_checks(ir,{},obj,1e-4))

    def test_private_cue_rejected(self):
        v=self.env.verify(self.row,self.response.replace('<think>','<think>Private guidance was used.'))
        self.assertTrue(v['raw_accepted']);self.assertFalse(v['accepted'])

    def test_missing_tags_and_hardcoded_value(self):
        v=self.env.verify(self.row,'```python\n'+validate.extract_python(self.response)+'\n```')
        self.assertTrue(v['raw_accepted']);self.assertFalse(v['accepted'])
        obj=self.row['package']['oracle']['objective_value']
        y=f'<think>Done.</think><model>Done.</model><python>print("Just print the best solution:", {obj!r})</python>'
        v=self.env.verify(self.row,y);self.assertTrue(v['raw_accepted']);self.assertFalse(v['accepted'])

    def test_no_code_execution_error_and_timeout(self):
        for y in ('no code','<python>raise RuntimeError("test")</python>'):
            self.assertFalse(self.env.verify(self.row,y)['accepted'])
        env=JobShopEnv(None);env.config['execution_timeout']=.1
        y='<think>Wait.</think><model>Wait.</model><python>print("test",flush=True)\nwhile True: pass</python>'
        v=env.verify(self.row,y)
        self.assertFalse(v['accepted']);self.assertEqual(v['validation']['execution']['status'],'timeout')
        json.dumps(v)

    def test_reference_and_tolerance(self):
        with self.assertRaises(ValueError):self.env.verify(self.row,self.response,12345)
        self.assertTrue(raw_execution.objective_matches(10,10.00099,1e-4))
        self.assertFalse(raw_execution.objective_matches(10,10.00101,1e-4))

    def test_registry_and_context_isolation(self):
        text=self.row['package']['question']
        registry=build_registry([{'id':'protected_item','question':text}])
        self.assertFalse(protected.audit_question(text,registry)['safe'])
        self.assertFalse(protected.audit_question(text.replace('100000','200000'),registry)['safe'])
        with protected.registry_scope(self.registry):
            self.assertTrue(protected.audit_question(text)['safe'])
            with protected.registry_scope(registry):self.assertFalse(protected.audit_question(text)['safe'])
            self.assertTrue(protected.audit_question(text)['safe'])
        with self.assertRaises(ValueError):build_registry([{'id':'','question':text}])

    def test_generation_protection_rejects(self):
        registry=build_registry([{'id':'protected_item','question':self.row['package']['question']}])
        with self.assertRaises(ValueError):
            JobShopEnv(examples.ScriptedModel([json.dumps(examples.SHELLS)]*2),protected_registry=registry).render_instance(self.spec)

    def test_collect_payload(self):
        model=examples.ScriptedModel([self.response]);env=JobShopEnv(model)
        self.assertTrue(env.collect_verify_response(self.row)['accepted'])
        self.assertEqual(model.calls,[dict(model=examples.MODEL,messages=env.make_messages(self.row)['aux'],seed=42,**env.config['sampling'])])

    def test_generate_accept_reject(self):
        for response,count in ((self.response,1),('no code',0)):
            env=JobShopEnv(examples.ScriptedModel([json.dumps(examples.SHELLS),response]),protected_registry=self.registry)
            self.assertEqual(len(env.generate_instance(42,1,[self.spec])),count)
            self.assertEqual(len(env.last_generation_audit),1)
        with self.assertRaises(ValueError):self.env.generate_instance(42,1,[])

    def test_pool_copy(self):
        rows=[{'domain':'jobshop','messages':[{'content':'unchanged'}]}]
        out=self.env.export_fixed_pool(rows);out[0]['messages'][0]['content']='changed'
        self.assertEqual(rows[0]['messages'][0]['content'],'unchanged')

    def test_analytic_statistics(self):
        got=JobShopEnv(None,test_set_B=self.dev).capability_estimation(examples.observations())
        self.assertEqual(got['raw_p1'],.5);self.assertEqual(got['aux_p1'],.75)
        for cell in got['by_level'].values():
            self.assertEqual(cell,dict(n=12,raw_correct=6,aux_correct=9,raw_p1=.5,aux_p1=.75,no_aux_joint_p1=.25))

    def test_probe_identity_and_pairing(self):
        records=examples.observations();env=JobShopEnv(examples.ScriptedModel([]),test_set_B=self.dev)
        expected=env.capability_estimation(records);lookup={(v['question_id'],v['condition']):v for v in records}
        with patch.object(env,'collect_verify_response',side_effect=lambda x,condition,seed:lookup[x['id'],condition]) as fn:
            self.assertEqual(env.capability_estimation(),expected);self.assertEqual(fn.call_count,144)
        for key,value in [('seed',43),('level','D5'),('model','different')]:
            bad=copy.deepcopy(records);bad[0][key]=value
            with self.assertRaises(ValueError):env.capability_estimation(bad)
        with self.assertRaises(ValueError):env.capability_estimation(records[:-1])
        with self.assertRaises(ValueError):JobShopEnv(None,test_set_B=self.dev[:-1]).capability_estimation(records)

    def test_probe_cli_no_synthetic_fallback(self):
        r=subprocess.run([sys.executable,str(ROOT/'run.py'),'probe'],capture_output=True,text=True,timeout=30)
        self.assertEqual(r.returncode,2);self.assertIn('probe requires',r.stderr)

    def test_http_generate_cli(self):
        calls=[];responses=iter([json.dumps(examples.SHELLS),self.response])
        class Handler(BaseHTTPRequestHandler):
            def log_message(self,*args):pass
            def do_POST(self):
                payload=json.loads(self.rfile.read(int(self.headers['Content-Length'])));calls.append(payload)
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
