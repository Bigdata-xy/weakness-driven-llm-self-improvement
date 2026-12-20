#!/usr/bin/env python3
"""Independent SOCP solve, verification, generation, DEV probe and synthetic demos."""
import argparse
import json
from pathlib import Path
from environment import SOCPEnv
from client import HTTPModel
from implementation import protected
import examples

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('operation',choices=['solve','verify','generate','probe','demo','demo-probe','registry'])
    p.add_argument('--instance',help='Prepared instance JSON; defaults to synthetic example')
    p.add_argument('--response',help='Response text for real verification; requires --instance and --registry')
    p.add_argument('--dev',help='Prepared 48-question DEV JSON list; defaults to bundled DEV')
    p.add_argument('--records',help='96 paired validated observations for probe')
    p.add_argument('--registry',help='Explicit protection hashes required for real model use')
    p.add_argument('--protected-data',dest='protected_data',type=Path,help='JSONL source for registry: en_question/en_question_original fields')
    p.add_argument('--protected-artifacts',type=Path,action='append',default=[])
    p.add_argument('--base-url')
    p.add_argument('--model')
    p.add_argument('--difficulty',choices=['D1','D2','D3','D4'],default='D1')
    p.add_argument('--variant',choices=['free_t_squared','free_t_squared_reversed','norm_hard_negative',
                   'explicit_t_nonnegative_squared','explicit_standard_norm','visible_links_only'],default='explicit_t_nonnegative_squared')
    p.add_argument('--focus',choices=['semantic_reconciliation','variable_domains','affine_signs','auxiliary_coverage',
                   'cone_grouping','dimension_indexing','objective_and_status','response_completeness','scalable_execution','end_to_end'],default='end_to_end')
    p.add_argument('--count',type=int,default=1)
    p.add_argument('--question-seed',type=int,default=100001)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--output',type=Path)
    args=p.parse_args()
    if args.base_url and not args.model:p.error('--base-url requires --model')
    model=HTTPModel(args.base_url,args.model) if args.base_url else None
    registry=read(args.registry) if args.registry else None
    if args.operation=='registry':
        if not args.protected_data:p.error('registry requires --protected-data')
        result=protected.build_registry(args.protected_data,args.protected_artifacts)
    elif args.operation=='probe':
        if not args.records and (model is None or registry is None):p.error('probe requires --records or --base-url, --model and --registry')
        dev=read(args.dev) if args.dev else examples.dev_set()
        env=SOCPEnv(model,test_set_B=dev,protected_registry=registry)
        result=env.capability_estimation(read(args.records) if args.records else None)
    elif args.operation=='demo-probe':
        if args.dev:p.error('demo-probe uses bundled DEV only')
        result=dict(synthetic_test=True,model_evaluation=False,
                    statistics=SOCPEnv(None,test_set_B=examples.dev_set()).capability_estimation(examples.observations()))
    elif args.operation=='generate':
        if model is None or registry is None:p.error('generate requires --base-url, --model and --registry')
        if args.count<1:p.error('--count must be positive')
        env=SOCPEnv(model,protected_registry=registry)
        specs=[]
        for i in range(args.count):
            spec=examples.specification(args.difficulty,args.question_seed+i*1000,args.variant,args.focus)
            spec.update(model=args.model,split='train',id=f'socp_{args.difficulty}_{args.question_seed+i*1000}')
            specs.append(spec)
        accepted=env.generate_instance(args.seed,len(specs),specs)
        result=dict(mode='model_generation',new_model_inference=True,candidate_count=len(specs),accepted_count=len(accepted),
                    audit=env.last_generation_audit,accepted=[dict(instance=x,response=y,reference=a) for x,y,a in accepted])
    elif args.operation=='demo':
        x=examples.instance()
        model=examples.ScriptedModel([json.dumps(examples.SHELLS),examples.program(x)])
        env=SOCPEnv(model,protected_registry=examples.test_registry())
        accepted=env.generate_instance(42,1,[examples.specification()])
        result=dict(mode='synthetic_handwritten_example',new_model_inference=False,
                    accepted_count=len(accepted),audit=env.last_generation_audit)
    else:
        if args.response and (not args.instance or registry is None):p.error('real verify requires --instance and --registry')
        x=read(args.instance) if args.instance else examples.instance()
        env=SOCPEnv(None,protected_registry=registry if registry is not None else examples.test_registry())
        if args.operation=='solve':result=env.solve(x)
        else:
            y=Path(args.response).read_text() if args.response else examples.program(x)
            result=env.verify(x,y,seed=args.seed,model_name=args.model or examples.MODEL)
            result['synthetic_test']=not bool(args.response)
    text=json.dumps(result,ensure_ascii=False,indent=2)+'\n'
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(text,encoding='utf-8')
        print(json.dumps({'output':str(args.output),'operation':args.operation,'completed':True}))
    else:print(text,end='')

if __name__=='__main__':main()
