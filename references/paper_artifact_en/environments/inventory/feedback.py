"""Paired fixed DEV statistics."""
def estimate(self, records=None):
    """Paired DEV: plain execution rate, assisted joint rate, plain joint diagnostic."""
    if self.B is None:
        raise ValueError('Provide the 48-item fixed Inventory DEV')
    ids = {x['id']: x for x in self.B}
    levels = self.config['levels']
    if len(self.B) != 48 or len(ids) != 48 or any((x['domain'] != 'inventory' for x in self.B)):
        raise ValueError('DEV must contain 48 distinct Inventory instances')
    if any((sum((x['level'] == level for x in self.B)) != 12 for level in levels)):
        raise ValueError('DEV must contain 12 instances per level')
    if records is None:
        records = [self.collect_verify_response(x, condition=c, seed=42) for x in self.B for c in ('no_aux', 'aux')]
    keys = {(v['question_id'], v['condition']) for v in records}
    if len(records) != 96 or keys != {(i, c) for i in ids for c in ('no_aux', 'aux')}:
        raise ValueError('Expected exactly 96 paired DEV observations')
    models = {v['model'] for v in records}
    if len(models) != 1 or (self.M is not None and models != {self.M.name}):
        raise ValueError('DEV observations must use one model')
    for v in records:
        if v['domain'] != 'inventory' or v['status'] != 'validated' or v['seed'] != 42 or (v['level'] != ids[v['question_id']]['level']):
            raise ValueError('Observation identity/level/seed mismatch')
    by_level = {}
    for level in levels:
        no = [v for v in records if v['level'] == level and v['condition'] == 'no_aux']
        aux = [v for v in records if v['level'] == level and v['condition'] == 'aux']
        a = sum((v['raw_accepted'] for v in no))
        b = sum((v['accepted'] for v in aux))
        by_level[level] = dict(n=12, raw_correct=a, aux_correct=b, raw_p1=a / 12, aux_p1=b / 12, no_aux_joint_p1=sum((v['accepted'] for v in no)) / 12)
    return dict(by_level=by_level, raw_p1=sum((v['raw_p1'] for v in by_level.values())) / 4, aux_p1=sum((v['aux_p1'] for v in by_level.values())) / 4)
