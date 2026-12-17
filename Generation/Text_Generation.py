from numbers import Integral

import numpy as np


def greedy_generate(model, tokenizer, prompt, max_new_tokens):
    if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, Integral):
        raise TypeError("max_new_tokens must be an integer.")
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens must be non-negative.")

    token_ids = tokenizer.encode(prompt)
    if not token_ids:
        raise ValueError("Prompt must not be empty.")

    for _ in range(max_new_tokens):
        context = token_ids[-model.max_seq_len:]
        X = np.array([context], dtype=np.int64)
        logits = model.forward(X)

        last_logits = logits.data[0, -1, :]
        if not np.isfinite(last_logits).all():
            raise FloatingPointError("Non-finite logits during generation.")

        next_token_id = int(np.argmax(last_logits))
        token_ids.append(next_token_id)

    return tokenizer.decode(token_ids)
