"""Audited public business/clarified rendering; unchanged scheduling relations."""
import itertools
import hashlib
import re
from collections import defaultdict

RECORD_HEADERS = ("Verified operations record", "Complete scheduling record", "Confirmed production specification", "Final operating data")

def job_business(package):
    ir = package['canonical_ir']
    assert package['instance']['conflict_mode'] == 'P5_machine_groups'
    operations = ir['operations']
    lookup = {o['key']: o for o in operations}
    assert len(lookup) == len(operations)
    derived = {tuple(sorted(pair)) for group in ir['machine_groups'].values() for pair in itertools.combinations(group, 2)}
    declared = {tuple(sorted((p['first'], p['second']))) for p in ir['conflict_pairs']}
    assert derived == declared, 'Cannot hide nonstandard conflict rules'
    for pair in ir['conflict_pairs']:
        assert pair['lag_first_before_second'] == lookup[pair['first']]['processing_time']
        assert pair['lag_second_before_first'] == lookup[pair['second']]['processing_time']
    expected_edges = set()
    for job in package['instance']['jobs']:
        ops = job['operations']
        jid = job['job_id']
        for (a, b) in zip(ops, ops[1:]):
            expected_edges.add((f"J{jid}_O{a['operation_id']}", f"J{jid}_O{b['operation_id']}", a['processing_time']))
    assert expected_edges == {(a['before'], a['after'], a['lag']) for a in ir['precedence_arcs']}
    background = package['question_record']['rewrite_shells']['context']
    assert not re.search('\\b(binary|big.?m|gurobi|slack|oracle)\\b', background, re.I)
    parts = [background, 'The full operation list is given below. Within each job, the listed order is the required processing order.']
    for job in package['instance']['jobs']:
        parts.append(f"Job {job['job_id']}: " + '; '.join((f"operation {o['operation_id']} takes {o['processing_time']} time units on machine {o['machine_id']}" for o in job['operations'])) + '.')
    parts += ['All jobs are available at time zero. An operation starts only after the previous operation of its job has finished. Operations cannot be interrupted, and a machine can process only one operation at a time. There are no additional waiting periods or resource restrictions.', 'Find the minimum time required to finish all jobs.']
    text = '\n\n'.join(parts)
    assert not re.search('binary|100000|big.?m|unordered|binding recap', text, re.I)
    return (text, {'status': 'checked_standard_job_semantics', 'operations': len(operations), 'precedence_arcs': len(expected_edges), 'conflict_pairs': len(derived), 'reference_and_private_guidance_not_used_by_renderer': True})
def pairs(groups):
    return {tuple(sorted(pair)) for group in groups for pair in itertools.combinations(group, 2)}

def facts(package):
    assert package['instance']['conflict_mode'] == 'P5_machine_groups'
    ir = package['canonical_ir']
    durations = {o['key']: o['processing_time'] for o in ir['operations']}
    jobs = package['instance']['jobs']
    (observed, groups, precedence) = ({}, defaultdict(list), set())
    assert len({j['job_id'] for j in jobs}) == len(jobs)
    for job in jobs:
        j = job['job_id']
        ops = job['operations']
        assert [o['operation_id'] for o in ops] == list(range(len(ops)))
        for op in ops:
            key = f"J{j}_O{op['operation_id']}"
            assert key not in observed and int(op['processing_time']) == op['processing_time']
            observed[key] = op['processing_time']
            groups[op['machine_id']].append(key)
        precedence.update(((f"J{j}_O{a['operation_id']}", f"J{j}_O{b['operation_id']}", a['processing_time']) for (a, b) in zip(ops, ops[1:])))
    assert observed == durations
    assert precedence == {(a['before'], a['after'], a['lag']) for a in ir['precedence_arcs']}
    conflicts = {tuple(sorted((a['first'], a['second']))) for a in ir['conflict_pairs']}
    assert pairs(groups.values()) == pairs(ir['machine_groups'].values()) == conflicts
    for pair in ir['conflict_pairs']:
        assert pair['lag_first_before_second'] == durations[pair['first']]
        assert pair['lag_second_before_first'] == durations[pair['second']]
    context = package['question_record']['rewrite_shells']['context']
    assert isinstance(context, str) and context.strip()
    return (jobs, durations, conflicts, context)

def audit(text, mode, package):
    (jobs, expected, conflicts, _) = facts(package)
    (seen, groups, job_order) = ({}, defaultdict(list), {})
    if mode == 'clarified':
        headers = [header for header in RECORD_HEADERS if header in text]
        assert len(headers) == 1 and text.count(headers[0]) == 1
        body = text.split(headers[0], 1)[1]
        for (jid, data) in re.findall('^Job (\\d+): (.+)$', body, re.M):
            jid = int(jid)
            assert jid not in job_order
            values = [(int(k), int(v)) for (k, v) in re.findall('O(\\d+)=(\\d+)', data)]
            job_order[jid] = [k for (k, _) in values]
            for (k, value) in values:
                key = f'J{jid}_O{k}'
                assert key not in seen
                seen[key] = value
        memberships = set()
        for (gid, data) in re.findall('^Shared resource (\\d+): (.+)$', body, re.M):
            for (jid, oid) in re.findall('J(\\d+)/O(\\d+)', data):
                key = f'J{int(jid)}_O{int(oid)}'
                assert key not in memberships and key in seen
                memberships.add(key)
                groups[gid].append(key)
        for clause in ['Any operation absent from these groups has a dedicated machine.', 'Each job must follow its listed operation order, with no extra setup or waiting time.', 'Find the earliest time by which all operations can be completed.']:
            assert clause in body
    else:
        assert mode == 'business'
        for (jid, data) in re.findall('^Job (\\d+): (.+)$', text, re.M):
            jid = int(jid)
            assert jid not in job_order
            values = [(int(k), int(v), int(m)) for (k, v, m) in re.findall('operation (\\d+) takes (\\d+) time units on machine (\\d+)', data)]
            job_order[jid] = [k for (k, _, _) in values]
            for (k, value, machine) in values:
                key = f'J{jid}_O{k}'
                assert key not in seen
                seen[key] = value
                groups[machine].append(key)
        assert 'There are no additional waiting periods or resource restrictions.' in text
    assert seen == expected, 'Public duration/key table differs from the canonical instance'
    assert job_order == {j['job_id']: [o['operation_id'] for o in j['operations']] for j in jobs}
    assert pairs(groups.values()) == conflicts, 'Public resource groups change conflict relations'
    assert not re.search('\\b(oracle|reference answer|binary|gurobi)\\b|big.?m|100000', text, re.I)
    return {'mathematical_records_round_trip_checked': True, 'operations': len(seen), 'conflicts': len(conflicts), 'precedence_arcs': sum((len(v) - 1 for v in job_order.values())), 'uses_model_written_context': True, 'oracle_accessed': False, 'objective_value_or_solution_in_public_text': False, 'mode': mode}

def render(package, mode):
    (jobs, _, conflicts, context) = facts(package)
    if mode == 'business':
        (text, _) = job_business(package)
    else:
        assert mode == 'clarified'
        parts = [context, 'The planning note below describes selected parts of the schedule. It is not a complete allocation of shared equipment.']
        first = jobs[0]
        parts.append(f"For example, Job {first['job_id']} contains {len(first['operations'])} operations that must be processed in their listed order.")
        if conflicts:
            (a, b) = sorted(conflicts)[0]
            parts.append(f"As one equipment-sharing example, {a.replace('_', '/')} and {b.replace('_', '/')} use the same resource and cannot run simultaneously.")
        ordinal = int(hashlib.sha256(package['instance']['instance_id'].encode()).hexdigest()[:8], 16)
        parts += [RECORD_HEADERS[ordinal % len(RECORD_HEADERS)], 'This record is complete and takes precedence over illustrative or incomplete planning notes. The notation Jj/Ok means operation k of job j; operation numbering starts at zero. Each O entry below gives its processing duration in time units.']
        for job in jobs:
            parts.append(f"Job {job['job_id']}: " + '; '.join((f"O{o['operation_id']}={int(o['processing_time'])}" for o in job['operations'])) + '.')
        shared = [group for group in package['canonical_ir']['machine_groups'].values() if len(group) > 1]
        for (i, group) in enumerate(shared):
            parts.append(f'Shared resource {i}: ' + ', '.join((key.replace('_', '/') for key in group)) + '.')
        if not shared:
            parts.append('No two operations share a machine.')
        parts += ['Any operation absent from these groups has a dedicated machine.', 'Each job must follow its listed operation order, with no extra setup or waiting time. All jobs are available at time zero, operations cannot be interrupted, and each machine handles at most one operation at a time.', 'Find the earliest time by which all operations can be completed.']
        text = '\n\n'.join(parts)
    return (text, audit(text, mode, package))
