"""Integrality-tolerance guard for the structural audit branch only."""
import re

def apply_numeric_safety_repair(response: str) -> tuple[str, list[str]]:
    """Insert only the Gurobi integrality-tolerance guard when the model omitted it.

    The generated questions intentionally retain the stated loose Big-M
    value.  On unit-duration instances, Gurobi's default IntFeasTol can otherwise admit
    a binary value near 1e-5 and turn M*y into a full unit of artificial separation.
    This deterministic repair supplies no relation, optimum, or schedule; it merely
    preserves the numerical-safety line already present in the private G3 scaffold.
    """
    if 'IntFeasTol' in response:
        return (response, [])
    pattern = re.compile('(?m)^(?P<indent>\\s*)(?P<name>[A-Za-z_]\\w*)\\s*=\\s*gp\\.Model\\([^\\n]*\\)\\s*$')
    match = pattern.search(response)
    if match is None:
        return (response, [])
    insertion = match.group(0) + '\n' + match.group('indent') + match.group('name') + '.Params.IntFeasTol = 1e-9'
    repaired = response[:match.start()] + insertion + response[match.end():]
    return (repaired, ['inserted_gurobi_int_feas_tol_1e-9'])
