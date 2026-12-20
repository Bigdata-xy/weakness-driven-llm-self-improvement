#!/usr/bin/env python3
"""Test this package, optionally from an isolated external copy."""
import argparse
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parent


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--detached',action='store_true',help='Copy package to a temporary directory, clear PYTHONPATH, and test there')
    parser.add_argument('--report',type=Path,default=ROOT/'reports/reproducibility.json')
    args=parser.parse_args()
    if args.detached:
        with tempfile.TemporaryDirectory(prefix='inventory-standalone-') as tmp:
            target=Path(tmp)/'inventory'
            shutil.copytree(ROOT,target,ignore=shutil.ignore_patterns('__pycache__','reports','.venv','venv','.git','output'))
            env=os.environ.copy();env.pop('PYTHONPATH',None);env['PYTHONNOUSERSITE']='1'
            child_report=target/'reports/reproducibility.json'
            child=subprocess.run([sys.executable,str(target/'run_checks.py'),'--report',str(child_report)],
                                 cwd=tmp,env=env,text=True,capture_output=True)
            print(child.stdout,end='');print(child.stderr,end='',file=sys.stderr)
            if not child_report.exists():return child.returncode or 1
            report=json.loads(child_report.read_text())
            report['detached_copy_test']=dict(passed=child.returncode==0,pythonpath_cleared=True,
                source_tree_outside_working_directory=True,only_inventory_directory_copied=True)
            args.report.parent.mkdir(parents=True,exist_ok=True)
            args.report.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
            shutil.copy2(child_report.with_suffix('.log'),args.report.with_suffix('.log'))
            return child.returncode
    stream=io.StringIO()
    suite=unittest.defaultTestLoader.discover(str(ROOT),pattern='test_environment.py')
    result=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
    log=stream.getvalue();print(log,end='')
    # Exercise the executable entry point from a different CWD as well.
    cli_checks=[]
    with tempfile.TemporaryDirectory(prefix='inventory-cli-check-') as tmp:
        for command in ('solve','verify','demo-probe','demo'):
            dest=Path(tmp)/f'{command}.json'
            process=subprocess.run([sys.executable,str(ROOT/'run.py'),command,'--output',str(dest)],
                                   cwd=tmp,capture_output=True,text=True,timeout=360)
            cli_checks.append(dict(command=command,passed=process.returncode==0 and dest.exists(),
                                   stderr=process.stderr))
    import gurobipy
    source_files=[p for pattern in ('*.py','*.json','*.md','requirements.txt','fixtures/dev/*.json','configs/*.json','fixtures/*.md','implementation/*.py')
                  for p in ROOT.glob(pattern) if p.is_file()]
    files={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
           for p in sorted(set(source_files))}
    report=dict(protocol='inventory_structural_v1',at=datetime.now(timezone.utc).isoformat(),
        tests_run=result.testsRun,failures=len(result.failures),errors=len(result.errors),
        skipped=len(result.skipped),passed=result.wasSuccessful() and all(x['passed'] for x in cli_checks),
        cli_checks=cli_checks,python_version=sys.version.split()[0],gurobi_version=list(gurobipy.gurobi.version()),
        synthetic_probe_observations=96,dev_instances=48,
        test_data_kind='synthetic_labels_and_handwritten_programs',
        new_model_inference=False,real_solver_execution=True,files_sha256=files)
    args.report.parent.mkdir(parents=True,exist_ok=True)
    args.report.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    args.report.with_suffix('.log').write_text(log)
    print(json.dumps({k:v for k,v in report.items() if k!='files_sha256'},ensure_ascii=False,indent=2))
    return 0 if report['passed'] else 1


if __name__=='__main__':
    raise SystemExit(main())
