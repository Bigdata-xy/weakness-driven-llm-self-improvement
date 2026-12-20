"""Build caller-owned protection hashes without retaining protected question text."""
try:
    from .implementation.common import text_sha256,normalize_text,hashed_word_ngrams
except ImportError:
    from implementation.common import text_sha256,normalize_text,hashed_word_ngrams

def build_registry(rows):
    records=[]
    for index,row in enumerate(rows):
        source_id=str(row.get('id',f'protected_{index}'))
        if not source_id:raise ValueError('Protected IDs must not be empty')
        questions=[row[k] for k in ('question','en_question','en_question_original') if row.get(k)]
        if not questions:raise ValueError('Every protected row must contain a question field')
        for number,text in enumerate(questions):
            if not isinstance(text,str):raise ValueError('Question must be a string')
            records.append(dict(protected_id=f'{source_id}_{number}',source_item_id=source_id,source_group='provided',
                raw_sha256=text_sha256(text),normalized_sha256=text_sha256(normalize_text(text)),
                number_normalized_sha256=text_sha256(normalize_text(text,normalize_numbers=True)),
                number_normalized_3gram_hashes=sorted(hashed_word_ngrams(text))))
    if not records:raise ValueError('Provide at least one protected question')
    return {'records':records}
