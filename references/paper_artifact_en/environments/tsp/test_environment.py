"""Self-contained functional and fixed-regression tests, including real Gurobi."""
import copy
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

from environment import TSPEnv, digest
import core
import execution
import raw_execution
import examples


def semantic(v):
    if isinstance(v,dict):
        return {k:semantic(x) for k,x in v.items()
                if k not in ('prepared_at','finished_at','elapsed_seconds','execution','binary_validation_logs')}
    if isinstance(v,list):return [semantic(x) for x in v]
    return v


program = examples.program


class EnvironmentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spec=examples.specification()
        cls.row=examples.instance()
        cls.env=TSPEnv(None)
        cls.dev=examples.dev_set()

    def test_render_deterministic(self):
        a=TSPEnv(examples.ScriptedModel([examples.CONTEXT])).render_instance(self.spec)
        b=TSPEnv(examples.ScriptedModel([examples.CONTEXT])).render_instance(self.spec)
        self.assertEqual(semantic(a),semantic(b))
        self.assertEqual(a['package']['canonical_ir'],core.generate_instance(self.spec['seed'],4)['canonical_ir'])

    def test_generation_all_levels(self):
        for n in (4,5,6):
            for seed in (1,123,987):
                with self.subTest(n=n,seed=seed):
                    p=core.generate_instance(seed,n)
                    self.assertEqual(p,core.generate_instance(seed,n))
                    self.assertTrue(self.env._has_lower_cost_subtour(p))
                    self.assertEqual(self.env.solve(p),p['canonical_ir']['oracle'])

    def test_invalid_city_count(self):
        for n in (0,3,7):
            with self.assertRaises(ValueError):core.generate_instance(123,n)

    def test_probe_cli_requires_measurements(self):
        result=subprocess.run([sys.executable,str(Path(__file__).with_name('run.py')),'probe'],
                              capture_output=True,text=True,timeout=30)
        self.assertEqual(result.returncode,2)
        self.assertIn('probe requires --records',result.stderr)

    def test_gap_formula_and_zero_gap(self):
        for row in self.dev:
            ir=row['package']['canonical_ir']
            self.assertEqual(ir['relative_subtour_gap'],(ir['oracle']['objective']-ir['cycle_cover_oracle']['objective'])/ir['oracle']['objective'])
        self.assertFalse(self.env._has_lower_cost_subtour(core.generate_equal_gap_instance(123,4)))

    def test_reference_solve_all_dev(self):
        import itertools
        for row in self.dev:
            matrix=row['package']['canonical_ir']['matrix'];n=len(matrix)
            costs=[]
            for order in itertools.permutations(range(1,n)):
                route=(0,)+order+(0,)
                costs.append(sum(matrix[a][b] for a,b in zip(route,route[1:])))
            self.assertEqual(self.env.solve(row)['objective'],min(costs))

    def test_dev_message_construction(self):
        for row in self.dev:
            pair=self.env.make_messages(row)
            self.assertIn(row['package']['question'],pair['no_aux'][1]['content'])
            self.assertEqual(pair['aux'][0],pair['no_aux'][0])
            self.assertIn(self.env.guidance(row),pair['aux'][1]['content'])
            self.assertNotIn('cycle_cover_oracle',pair['aux'][1]['content'])

    def test_prompt_and_template_consistency(self):
        with self.assertRaises(ValueError):TSPEnv(None,aux_prompt_P='changed')
        with self.assertRaises(ValueError):TSPEnv(None,template_T={})
        self.assertIn('upper-triangle dictionary',self.env.guidance(self.row))

    def test_rewrite_retry(self):
        model=examples.ScriptedModel(['{"context":"Every city must be visited once."}',examples.CONTEXT])
        row=TSPEnv(model).render_instance(self.spec)
        self.assertEqual(row['package']['canonical_ir'],self.row['package']['canonical_ir'])
        self.assertEqual([r['seed'] for r in model.calls],[self.spec['seed'],self.spec['seed']+13])

    def test_rewrite_budget_exhaustion(self):
        n=self.env.config['rewrite_attempts'];model=examples.ScriptedModel(['invalid']*n)
        with self.assertRaisesRegex(ValueError,'rewrite rejected'):TSPEnv(model).render_instance(self.spec)
        self.assertEqual(len(model.calls),n)

    def test_instance_identity(self):
        for field,value in [('model','wrong'),('domain','socp'),('level','N6')]:
            spec=copy.deepcopy(self.spec);spec[field]=value
            with self.assertRaises(ValueError):TSPEnv(examples.ScriptedModel([])).render_instance(spec)

    def test_joint_gate_real_execution(self):
        result=self.env.verify(self.row,program(self.row))
        self.assertEqual(result['accepted'],result['structured_accepted'] and result['raw_accepted'])
        self.assertTrue(result['accepted'])
        self.assertEqual(result['response'],program(self.row))

    def test_real_mtz_all_levels(self):
        for level in ('N4','N5','N6'):
            row=next(x for x in self.dev if x['level']==level)
            self.assertTrue(self.env.verify(row,program(row))['accepted'])

    def test_cycle_cover_rejected(self):
        result=self.env.verify(self.row,program(self.row,False))
        self.assertFalse(result['accepted']);self.assertFalse(result['raw_accepted'])

    def test_missing_tags_rejected(self):
        text=program(self.row).replace('<think>','').replace('</think>','')
        result=self.env.verify(self.row,text)
        self.assertTrue(result['raw_accepted']);self.assertFalse(result['accepted'])

    def test_private_guidance_leak_rejected(self):
        result=self.env.verify(self.row,program(self.row)+'\nPrivate assistance')
        self.assertTrue(result['raw_accepted']);self.assertFalse(result['accepted'])

    def test_hardcoded_answer_rejected(self):
        text=f'<think>Done</think><model>Done</model><python>print("Just print the best solution:",{self.row["package"]["answer"]})</python>'
        self.assertFalse(self.env.verify(self.row,text)['accepted'])

    def test_no_code_and_error(self):
        for text in ['The answer is 0.','<python>raise RuntimeError("test")</python>']:
            self.assertFalse(self.env.verify(self.row,text)['accepted'])

    def test_execution_timeout(self):
        result=raw_execution.grade('<python>while True: pass</python>',0,timeout=.05)
        self.assertFalse(result['accepted']);self.assertEqual(result['status'],'execution_timeout')

    def test_objective_tolerance(self):
        self.assertTrue(execution.correct(100,100.009,1e-4))
        self.assertFalse(execution.correct(100,100.011,1e-4))
        self.assertFalse(execution.correct(100,None,1e-4))

    def test_reference_mismatch(self):
        with self.assertRaises(ValueError):self.env.verify(self.row,'',-999)

    def test_collect_exact_payload(self):
        model=examples.ScriptedModel([program(self.row)]);env=TSPEnv(model)
        result=env.collect_verify_response(self.row,seed=42)
        self.assertTrue(result['accepted'])
        self.assertEqual(model.calls,[dict(model=examples.MODEL,messages=env.make_messages(self.row)['aux'],
                                          seed=42,**env.config['sampling'])])

    def test_candidate_collection(self):
        model=examples.ScriptedModel([examples.CONTEXT,program(self.row)]);env=TSPEnv(model)
        accepted=env.generate_instance(42,1,[self.spec])
        self.assertEqual(len(accepted),1)
        self.assertEqual(accepted[0][1],program(self.row))
        self.assertEqual(accepted[0][2],self.env.solve(self.row))
        with self.assertRaises(ValueError):env.generate_instance(42,1)
        failed=TSPEnv(examples.ScriptedModel([examples.CONTEXT,'no code']))
        self.assertEqual(failed.generate_instance(42,1,[self.spec]),[])

    def test_http_generate_cli(self):
        spec=self.spec
        calls=[]
        responses=iter([examples.CONTEXT,program(self.row)])
        class Handler(BaseHTTPRequestHandler):
            def log_message(self,*args):pass
            def do_POST(self):
                if self.path!='/v1/chat/completions':
                    self.send_error(404);return
                data=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                calls.append(data)
                payload=json.dumps({'model':examples.MODEL,'choices':[{'message':{'content':next(responses)}}]}).encode()
                self.send_response(200);self.send_header('Content-Type','application/json')
                self.send_header('Content-Length',str(len(payload)));self.end_headers();self.wfile.write(payload)
        server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
        thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                output=Path(tmp)/'generated.json'
                cli=Path(__file__).resolve().parent/'run.py'
                p=subprocess.run([sys.executable,str(cli),'generate','--base-url',f'http://127.0.0.1:{server.server_port}',
                    '--model',examples.MODEL,'--count','1','--cities','4','--question-seed',str(spec['seed']),
                    '--seed','42','--output',str(output)],cwd=tmp,capture_output=True,text=True,timeout=360)
                self.assertEqual(p.returncode,0,p.stderr)
                result=json.loads(output.read_text());self.assertEqual(result['accepted_count'],1)
                self.assertEqual(len(calls),2)
                self.assertEqual(calls[1],dict(model=examples.MODEL,messages=self.env.make_messages(self.row)['aux'],seed=42,**self.env.config['sampling']))
        finally:
            server.shutdown();server.server_close();thread.join()

    def test_fixed_pool_copy(self):
        rows=[dict(domain='tsp',messages=[dict(role='assistant',content='immutable')])]
        copied=self.env.export_fixed_pool(rows);self.assertEqual(copied,rows)
        copied[0]['messages'][0]['content']='changed';self.assertEqual(rows[0]['messages'][0]['content'],'immutable')

    def test_analytic_probe_statistics(self):
        got=TSPEnv(None,test_set_B=self.dev).capability_estimation(examples.observations())
        for cell in got['by_level'].values():
            self.assertEqual(cell,dict(n=12,raw_correct=6,aux_correct=9,raw_p1=.5,aux_p1=.75,no_aux_joint_p1=.25))
        self.assertEqual(got['raw_p1'],.5);self.assertEqual(got['aux_p1'],.75)

    def test_probe_pairing_and_collection(self):
        rows=examples.observations();model=examples.ScriptedModel([],name=rows[0]['model'])
        env=TSPEnv(model,test_set_B=self.dev)
        expected=env.capability_estimation(rows)
        lookup={(v['question_id'],v['condition']):v for v in rows}
        with patch.object(env,'collect_verify_response',side_effect=lambda x,condition,seed:lookup[x['id'],condition]) as collector:
            self.assertEqual(env.capability_estimation(),expected);self.assertEqual(collector.call_count,72)
        with self.assertRaises(ValueError):env.capability_estimation(rows[:-1])
        bad=copy.deepcopy(rows);bad[0]['seed']=43
        with self.assertRaises(ValueError):env.capability_estimation(bad)
        with self.assertRaises(ValueError):TSPEnv(None,test_set_B=self.dev[:-1]).capability_estimation(rows)


if __name__=='__main__':
    unittest.main(verbosity=2)
