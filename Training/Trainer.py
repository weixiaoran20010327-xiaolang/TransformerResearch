import numpy as np


def train_one_epoch(model, dataloader, loss_fn, optimizer):
    total_loss = 0.0
    total_tokens = 0

    for X, Y in dataloader:
        optimizer.zero_grad()

        logits = model.forward(X)
        loss = loss_fn.forward(logits, Y)

        loss_value = float(loss.data)

        if not np.isfinite(loss_value):
            raise FloatingPointError(f"Non-finite training loss: {loss_value}")

        loss.backward()
        optimizer.step()

        total_loss += loss_value * Y.size
        total_tokens += Y.size

    if total_tokens == 0:
        raise ValueError("No training tokens were processed.")

    return total_loss / total_tokens