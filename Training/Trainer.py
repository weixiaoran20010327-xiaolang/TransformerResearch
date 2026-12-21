import numpy as np


def train_one_epoch(model, dataloader, loss_fn, optimizer, *, ignore_index=None):
    total_loss = 0.0
    total_tokens = 0

    for X, Y in dataloader:
        optimizer.zero_grad()

        logits = model.forward(X)
        loss = loss_fn.forward(logits, Y, ignore_index=ignore_index)

        loss_value = float(loss.data)

        if not np.isfinite(loss_value):
            raise FloatingPointError(f"Non-finite training loss: {loss_value}")

        loss.backward()
        optimizer.step()

        valid_tokens = Y.size if ignore_index is None else np.count_nonzero(Y != ignore_index)
        total_loss += loss_value * valid_tokens
        total_tokens += valid_tokens

    if total_tokens == 0:
        raise ValueError("No training tokens were processed.")

    return total_loss / total_tokens
