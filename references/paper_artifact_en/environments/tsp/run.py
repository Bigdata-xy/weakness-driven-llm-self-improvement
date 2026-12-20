#!/usr/bin/env python3
"""Standalone solve, verify, probe, generate, and synthetic demonstrations."""
import argparse
import json
from pathlib import Path

from environment import TSPEnv
from client import HTTPModel
import examples


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation',choices=['solve','verify','probe','generate','demo','demo-probe'])
    parser.add_argument('--instance',help='Prepared instance JSON; defaults to synthetic example')
    parser.add_argument('--response',help='UTF-8 response text for verify')
    parser.add_argument('--dev',help='Prepared 36-instance DEV JSON list; defaults to bundled DEV')
    parser.add_argument('--records',help='72 validated paired observations for probe')
    parser.add_argument('--base-url',help='Service root before /v1, e.g. http://127.0.0.1:8000')
    parser.add_argument('--model')
    parser.add_argument('--count',type=int,default=1,help='Candidate count, not accepted quota')
    parser.add_argument('--cities',type=int,choices=[4,5,6],default=4)
    parser.add_argument('--question-seed',type=int,default=100001)
    parser.add_argument('--seed',type=int,default=42,help='Response sampling seed')
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    if args.base_url and not args.model:parser.error('--base-url requires --model')
    instance=read(args.instance) if args.instance else examples.instance()
    model=HTTPModel(args.base_url,args.model) if args.base_url else None
    dev=read(args.dev) if args.dev else examples.dev_set()
    env=TSPEnv(model,test_set_B=dev)
    if args.operation=='solve':
        result=env.solve(instance)
    elif args.operation=='verify':
        response=Path(args.response).read_text(encoding='utf-8') if args.response else examples.program(instance)
        result=env.verify(instance,response,seed=args.seed,model_name=args.model)
    elif args.operation=='probe':
        if not args.records and model is None:parser.error('probe requires --records or --base-url and --model')
        observations=read(args.records) if args.records else None
        result=env.capability_estimation(observations)
    elif args.operation=='demo-probe':
        if args.dev:parser.error('demo-probe uses the bundled DEV only')
        result=dict(synthetic_test=True,model_evaluation=False,
                    statistics=env.capability_estimation(examples.observations()))
    elif args.operation=='demo':
        model=examples.ScriptedModel([examples.CONTEXT,examples.program(examples.instance())])
        env=TSPEnv(model)
        accepted=env.generate_instance(42,1,[examples.specification()])
        result=dict(mode='synthetic_handwritten_example',new_model_inference=False,
                    accepted_count=len(accepted),audit=env.last_generation_audit)
    else:
        if model is None:parser.error('generate requires --base-url and --model')
        if args.count<1:parser.error('--count must be positive')
        specs=[dict(id=f'tsp_N{args.cities}_{args.question_seed+i*1000}',domain='tsp',
                    level=f'N{args.cities}',split='train',seed=args.question_seed+i*1000,
                    controls={'n':args.cities},model=args.model) for i in range(args.count)]
        accepted=env.generate_instance(args.seed,len(specs),specs)
        result=dict(mode='model_generation',new_model_inference=True,candidate_count=len(specs),
                    accepted_count=len(accepted),audit=env.last_generation_audit,
                    accepted=[dict(instance=x,response=y,reference=a) for x,y,a in accepted])
    text=json.dumps(result,ensure_ascii=False,indent=2)+'\n'
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(text,encoding='utf-8')
        print(json.dumps({'output':str(args.output),'operation':args.operation,'completed':True}))
    else:
        print(text,end='')


if __name__=='__main__':
    main()
