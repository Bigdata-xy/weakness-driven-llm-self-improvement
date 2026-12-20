"""Wide, unit-duration operation-key conflict topology sampler."""
def diversified_focus(original, jobs, focus, rank, duration_high, rng):
    if focus != 'F4_operation_key_consistency' or rank != 4:
        return original(jobs, focus, rank, duration_high, rng)
    operations = [o for j in jobs for o in j['operations']]
    for (k, o) in enumerate(operations):
        o['machine_id'] = k
    within_jobs = rng.sample(jobs, rng.choice([1, 1, 2]))
    groups = [rng.sample(j['operations'], 2) for j in within_jobs]
    used = {id(o) for g in groups for o in g}
    remaining_jobs = [j for j in jobs if all((id(o) not in used for o in j['operations']))]
    cross_jobs = rng.sample(remaining_jobs, rng.randint(2, min(4, len(remaining_jobs))))
    position = rng.randrange(min((len(j['operations']) for j in cross_jobs)))
    cross = [j['operations'][position] for j in cross_jobs]
    groups.append(cross)
    used.update((id(o) for o in cross))
    if rng.random() < 0.65:
        available = [o for o in operations if id(o) not in used]
        extra = rng.sample(available, min(len(available), rng.choice([2, 3])))
        if len(extra) > 1:
            groups.append(extra)
    for group in groups:
        machine = group[0]['machine_id']
        for o in group:
            o['machine_id'] = machine
    ids = {x: i for (i, x) in enumerate(sorted({o['machine_id'] for o in operations}))}
    for o in operations:
        o['machine_id'] = ids[o['machine_id']]
    return len(ids)
