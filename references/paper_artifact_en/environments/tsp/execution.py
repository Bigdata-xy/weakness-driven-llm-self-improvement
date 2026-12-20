"""Executable TSP response checks and MTZ-oriented structural audit."""
from __future__ import annotations
import asyncio, os, re, signal
from pathlib import Path
from typing import Any

def make_messages(
    question: str,
    guidance: str,
    system_template: str,
    user_template: str,
) -> list[dict[str, str]]:
    enriched = question if not guidance else question + "\n\n" + guidance
    return [
        {"role": "system", "content": system_template},
        {"role": "user", "content": user_template.replace("{question}", enriched)},
    ]

def extract_code(text: str) -> str | None:
    match = re.search(r"<python>(.*?)</python>", text, re.DOTALL | re.IGNORECASE)
    if match:
        code = match.group(1).strip()
        nested = re.search(r"```(?:python)?\s*(.*?)```", code, re.DOTALL | re.IGNORECASE)
        return (nested.group(1) if nested else code).strip()
    match = re.search(r"```python\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
    return match.group(1).strip() if match else None

def tag_status(completion: str) -> dict[str, bool]:
    return {
        tag: bool(re.search(fr"<{tag}>.*?</{tag}>", completion, re.DOTALL | re.IGNORECASE))
        for tag in ("think", "model", "python")
    }

def instrument(code: str) -> tuple[str, bool, str | None]:
    marker = "__TSP_OBJECTIVE__"
    if marker in code:
        return code, False, None
    match = re.search(
        r"^(?P<indent>[ \t]*)(?P<model>[A-Za-z_]\w*)\s*\.\s*optimize\s*\(\s*\)\s*$",
        code,
        re.MULTILINE,
    )
    if match is None:
        return code, False, None
    indent, model = match.group("indent"), match.group("model")
    injection = (
        f"\n{indent}try:\n"
        f"{indent}    print('__TSP_OBJECTIVE__', float({model}.ObjVal))\n"
        f"{indent}    print('__TSP_MODEL_STATS__', int({model}.NumVars), int({model}.NumConstrs), int({model}.NumBinVars))\n"
        f"{indent}except Exception as __tsp_audit_error:\n"
        f"{indent}    print('__TSP_AUDIT_UNAVAILABLE__', repr(__tsp_audit_error))"
    )
    return code[: match.end()] + injection + code[match.end() :], True, model

def extract_marker(stdout: str, marker: str) -> list[float] | None:
    for line in stdout.splitlines():
        if marker in line:
            values = re.findall(r"-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?", line.split(marker, 1)[1])
            return [float(value) for value in values]
    return None

def extract_objective(stdout: str) -> float | None:
    values = extract_marker(stdout, "__TSP_OBJECTIVE__")
    if values:
        return values[0]
    for line in stdout.splitlines():
        if "Just print the best solution:" in line:
            values = re.findall(r"-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?", line)
            return float(values[0]) if values else None
    return None

async def execute(code: str, python_bin: Path, timeout: int, gate: asyncio.Semaphore) -> dict[str, Any]:
    async with gate:
        process: asyncio.subprocess.Process | None = None
        try:
            process = await asyncio.create_subprocess_exec(
                str(python_bin),
                "-c",
                code,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                start_new_session=True,
            )
            stdout_b, stderr_b = await asyncio.wait_for(process.communicate(), timeout=timeout)
            return {
                "returncode": process.returncode,
                "stdout": stdout_b.decode(errors="replace"),
                "stderr": stderr_b.decode(errors="replace"),
                "timeout": False,
            }
        except asyncio.TimeoutError:
            if process is not None and process.returncode is None:
                os.killpg(process.pid, signal.SIGKILL)
                await process.communicate()
            return {"returncode": 124, "stdout": "", "stderr": "timeout", "timeout": True}

def correct(expected: float, actual: float | None, tolerance: float) -> bool:
    return actual is not None and abs(actual - expected) / max(abs(expected), 1.0) <= tolerance

def relation_audit(
    row: dict[str, Any], completion: str, code: str | None, stats: list[float] | None
) -> dict[str, Any]:
    ir = row.get("canonical_ir")
    if not ir:
        return {
            "applicable": False,
            "language_mentions_subtour_control": None,
            "model_size_meets_mtz_ledger": None,
            "passed": None,
        }
    expected = ir["expected_mtz"]
    n = int(ir["city_count"])
    language = bool(
        re.search(r"\b(mtz|subtour|order variable|miller.tucker|lazy constraint)\b", completion, re.I)
    )
    code_relation = bool(
        code
        and (
            re.search(r"\b(mtz|subtour|lazyConstraints|cbLazy)\b", code, re.I)
            or (
                re.search(r"addVars?\s*\([^\n]*(?:lb\s*=\s*1|vtype\s*=\s*GRB\.CONTINUOUS)", code, re.I)
                and re.search(r"addConstr[^\n]*(?:\bu\s*\[|\border\s*\[)", code, re.I)
            )
        )
    )
    minimum_vars = int(expected["binary_arc_variables"]) + int(expected["order_variables_non_depot"])
    minimum_constraints = int(expected["degree_constraints"]) + int(expected["mtz_constraints"])
    size_ok = bool(
        stats
        and len(stats) >= 3
        and round(stats[0]) >= minimum_vars
        and round(stats[1]) >= minimum_constraints
        and round(stats[2]) >= n * (n - 1)
    )
    return {
        "applicable": True,
        "language_mentions_subtour_control": language,
        "code_contains_relation_mechanism": code_relation,
        "model_size_meets_mtz_ledger": size_ok,
        "minimum_variables": minimum_vars,
        "minimum_constraints": minimum_constraints,
        "minimum_binary_variables": n * (n - 1),
        "observed_stats": stats,
        "passed": language and code_relation and size_ok,
    }

def classify(
    generation_error: str | None,
    code: str | None,
    execution: dict[str, Any] | None,
    objective: float | None,
    expected: float,
    tolerance: float,
) -> str:
    if generation_error:
        return "generation_error"
    if code is None:
        return "code_not_extracted"
    assert execution is not None
    if execution["timeout"]:
        return "execution_timeout"
    if execution["returncode"] != 0:
        return "execution_error"
    if objective is None:
        return "objective_missing"
    return "correct" if correct(expected, objective, tolerance) else "objective_mismatch"
