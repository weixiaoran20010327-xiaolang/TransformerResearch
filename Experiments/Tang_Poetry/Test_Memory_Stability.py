import argparse
import gc
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from Auto_Diff.Tensor import Tensor
from Experiments.Tang_Poetry.Config import SEED, TOKENIZER_PATH
from Experiments.Tang_Poetry.Train import (
    build_datasets, build_dataloaders, build_model, build_optimizer,
)
from Neural_Network.Loss.Cross_Entropy_Loss import Cross_Entropy_Loss
from Tokenizer.Character_Tokenizer import Character_Tokenizer
from Training.Trainer import train_one_epoch, evaluate_loss


def memory():
    fields = {}
    for line in Path("/proc/self/status").read_text().splitlines():
        key = line.split(":")[0]
        if key in ("VmRSS", "VmHWM"):
            fields[key] = int(line.split()[1]) / 1024
    return fields["VmRSS"], fields["VmHWM"]


def count_tensors():
    return sum(isinstance(obj, Tensor) for obj in gc.get_objects())

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--every", type=int, default=10, help="Report every N batches")
    parser.add_argument("--limit-mib", type=int, default=4096,
                        help="Stop at a batch boundary if RSS exceeds this value")
    args = parser.parse_args()
    if min(args.epochs, args.every, args.limit_mib) <= 0:
        parser.error("All arguments must be positive.")
    tokenizer = Character_Tokenizer.load(TOKENIZER_PATH)
    train, val = build_dataloaders(*build_datasets(), tokenizer.pad_id)
    np.random.seed(SEED)
    model = build_model(len(tokenizer))
    optimizer = build_optimizer(model)
    loss_fn = Cross_Entropy_Loss()
    baseline = count_tensors()
    print(f"baseline={baseline} tensors, batches={len(train)}, GC={gc.isenabled()}", flush=True)

    for epoch in range(1, args.epochs + 1):
        start = perf_counter()
        samples = []

        def monitored_batches():
            for batch, (x, y) in enumerate(train, 1):
                yield x, y
                # Trainer still holds the current logits and loss at this point.
                rss, peak = memory()
                samples.append(rss)
                if batch == 1 or batch % args.every == 0 or batch == len(train):
                    print(f"epoch={epoch} batch={batch} shape={x.shape} "
                          f"RSS={rss:.1f} peak={peak:.1f} MiB "
                          f"live_in_step={count_tensors()}", flush=True)
                if rss > args.limit_mib:
                    raise MemoryError(f"RSS {rss:.1f} MiB exceeds batch guard")

        loss = train_one_epoch(model, monitored_batches(), loss_fn, optimizer,
                               ignore_index=tokenizer.pad_id)
        after_train = count_tensors()
        val_loss = evaluate_loss(model, val, loss_fn, ignore_index=tokenizer.pad_id)
        rss, peak = memory()
        print(f"epoch={epoch} train={loss:.6f} val={val_loss:.6f} "
              f"after_train={after_train} after_val={count_tensors()} "
              f"median_train_RSS={median(samples):.1f} end_RSS={rss:.1f} "
              f"peak={peak:.1f} MiB time={perf_counter()-start:.1f}s", flush=True)
        if rss > args.limit_mib:
            raise MemoryError("RSS exceeds guard after evaluation")


if __name__ == "__main__":
    main()
