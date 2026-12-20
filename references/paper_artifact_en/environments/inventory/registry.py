"""Build exclusion hashes from caller-supplied question records."""

try:
    from .implementation.common import hashed_word_ngrams, normalize_text, text_sha256
except ImportError:
    from implementation.common import hashed_word_ngrams, normalize_text, text_sha256


def build_registry(rows):
    records = []
    for i, row in enumerate(rows):
        texts = [row[k] for k in ("question", "en_question", "en_question_original") if row.get(k)]
        if not texts or not all(isinstance(t, str) for t in texts):
            raise ValueError("Each record requires a question string")
        for j, text in enumerate(texts):
            records.append(
                dict(
                    record_id=f'{row.get("id",i)}_{j}',
                    question_sha256=text_sha256(text),
                    normalized_sha256=text_sha256(normalize_text(text)),
                    number_normalized_5gram_hashes=sorted(hashed_word_ngrams(text)),
                )
            )
    if not records:
        raise ValueError("Provide at least one protected question")
    return {"records": records}
