
from Auto_Diff.Grad_Mode import no_grad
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

def generate(
    model,
    tokenizer,
    prompt="",
    *,
    max_new_tokens=128,
    temperature=1.0,
    top_k=None,
    seed=None,
):
    if not isinstance(prompt, str):
        raise TypeError("prompt must be a string.")

    if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, Integral):
        raise TypeError("max_new_tokens must be an integer.")
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens must be non-negative.")

    token_ids = tokenizer.encode(prompt, add_bos=True)
    rng = np.random.default_rng(seed)

    with no_grad():
        for _ in range(max_new_tokens):
            context = token_ids[-model.max_seq_len:]
            X = np.asarray([context], dtype=np.int64)

            logits = model.forward(X)

            next_logits = logits.data[0, -1, :].copy()

            if not np.isfinite(next_logits).all():
                raise FloatingPointError(
                    "Non-finite logits during generation."
                )

            for token_id in (tokenizer.pad_id, tokenizer.bos_id, tokenizer.unk_id):
                if token_id is not None:
                    next_logits[token_id] = -np.inf

            next_token_id = sample_next_token(next_logits, temperature, rng, top_k=top_k)
            if next_token_id == tokenizer.eos_id:
                break

            token_ids.append(next_token_id)

    return tokenizer.decode(token_ids, skip_boundary_tokens=True, skip_pad=True)

def sample_next_token(logits, temperature, rng, top_k=None):
    if isinstance(temperature, bool) or not isinstance(
        temperature, (int, float, np.integer, np.floating)
    ):
        raise TypeError("temperature must be a real number.")
    if not np.isfinite(temperature) or temperature < 0:
        raise ValueError("temperature must be finite and non-negative.")

    logits = np.asarray(logits, dtype=np.float64)
    if logits.ndim != 1 or logits.size == 0:
        raise ValueError("logits must be a non-empty 1D array.")

    max_logit = np.max(logits)
    if not np.isfinite(max_logit):
        raise ValueError("logits contain NaN or +inf, or all tokens are masked.")

    if top_k is not None:
        if isinstance(top_k, bool) or not isinstance(top_k, Integral):
            raise TypeError("top_k must be an integer or None.")
        if not 1 <= top_k <= logits.size:
            raise ValueError("top_k must be between 1 and the vocabulary size.")

    if temperature == 0:
        return int(np.argmax(logits))

    if top_k is not None and top_k < logits.size:
        indices = np.argsort(-logits, kind="stable")[:top_k]
        candidate_logits = logits[indices]
    else:
        indices = np.arange(logits.size)
        candidate_logits = logits

    with np.errstate(over="ignore", under="ignore"):
        weights = np.exp((candidate_logits - max_logit) / temperature)

    probabilities = weights / weights.sum()
    return int(rng.choice(indices, p=probabilities))
