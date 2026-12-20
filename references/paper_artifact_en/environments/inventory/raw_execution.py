"""Objective-only execution of unmodified model programs."""
from __future__ import annotations
import os, re, signal, subprocess, sys, tempfile
from pathlib import Path
from typing import Any

def extract_code(text: str) -> str | None:
    match = re.search(r"<python>(.*?)</python>", text, re.DOTALL | re.IGNORECASE)
    if match:
        code = match.group(1).strip()
        nested = re.search(r"```(?:python)?\s*(.*?)```", code, re.DOTALL | re.IGNORECASE)
        return (nested.group(1) if nested else code).strip()
    match = re.search(r"```python\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
    return match.group(1).strip() if match else None

def instrument_objective(code: str) -> tuple[str, bool, str | None]:
    if "__SIRL_JOINT_OBJECTIVE__" in code:
        return code, False, None
    pattern = re.compile(
        r"^(?P<indent>[ \t]*)(?P<model>[A-Za-z_]\w*)\s*\.\s*optimize\s*\(\s*\)\s*$",
        re.MULTILINE,
    )
    match = pattern.search(code)
    if match is None:
        return code, False, None
    indent = match.group("indent")
    model = match.group("model")
    injection = (
        f"\n{indent}try:\n"
        f"{indent}    print('__SIRL_JOINT_OBJECTIVE__', float({model}.ObjVal))\n"
        f"{indent}except Exception as __sirl_objective_error:\n"
        f"{indent}    print('__SIRL_OBJECTIVE_UNAVAILABLE__', repr(__sirl_objective_error))"
    )
    return code[: match.end()] + injection + code[match.end() :], True, model

def extract_objective(stdout: str) -> float | None:
    for marker in ("__SIRL_JOINT_OBJECTIVE__", "__SIRL_BASELINE_OBJECTIVE__"):
        for line in stdout.splitlines():
            if marker in line:
                values = re.findall(r"-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?", line)
                return float(values[-1]) if values else None
    for line in stdout.splitlines():
        if "Just print the best solution:" in line:
            values = re.findall(r"-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?", line)
            return float(values[0]) if values else None
    return None

def objective_matches(expected: float, actual: float | None, tolerance: float) -> bool:
    return actual is not None and abs(actual - expected) / max(abs(expected), 1.0) <= tolerance

def classify(
    generation_error: str | None,
    code: str | None,
    execution: dict[str, Any] | None,
    observed: float | None,
    expected: float,
    tolerance: float,
) -> str:
    if generation_error is not None:
        return "generation_error"
    if code is None:
        return "code_not_extracted"
    if execution is None:
        return "execution_missing"
    if execution["timeout"]:
        return "execution_timeout"
    if execution["returncode"] != 0:
        return "execution_error"
    if observed is None:
        return "objective_missing"
    return "correct" if objective_matches(expected, observed, tolerance) else "objective_mismatch"


def env():
    value=os.environ.copy()
    value.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="", PYTHONUNBUFFERED="1")
    return value

def grade(response,expected,timeout=180):
    code=extract_code(response);execution=None;observed=None
    if code:
        executable,_,_=instrument_objective(code)
        preamble="import resource\nresource.setrlimit(resource.RLIMIT_AS,(16*1024**3,16*1024**3))\nresource.setrlimit(resource.RLIMIT_FSIZE,(1024**3,1024**3))\nimport gurobipy as __v4_gp\n__v4_gp.setParam('Threads',1)\n__v4_gp.setParam('TimeLimit',180)\n"
        with tempfile.TemporaryDirectory(prefix='inventory-grade-') as work:
            p=subprocess.Popen([sys.executable,'-c',preamble+executable],cwd=work,env=env(),
                stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.PIPE,start_new_session=True)
            try:
                stdout,stderr=p.communicate(timeout=timeout);timed_out=False
            except subprocess.TimeoutExpired:
                os.killpg(p.pid,signal.SIGKILL);stdout,stderr=p.communicate();timed_out=True
            execution={'returncode':124 if timed_out else p.returncode,'stdout':stdout.decode(errors='replace'),
                'stderr':stderr.decode(errors='replace'),'timeout':timed_out}
        observed=extract_objective(execution['stdout'])
    status=classify(None,code,execution,observed,expected,1e-4)
    return {'status':status,'accepted':status=='correct','execution':execution,'observed':observed,
        'expected':expected,'raw_code_repaired':False}
