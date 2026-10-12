"""attach_vocab.py — add the BabyLM vocabulary to a BabyLM checkpoint saved before vocab saving.

The vocabulary is deterministic: the same block shuffle (blocks of 100 lines, Random(11))
followed by build_vocab, exactly as babylm_train.main does. Verified by the checkpoint's
embedding size and by refusing to overwrite a vocabulary that is already there.
Run: .venv/Scripts/python.exe experiments/neural/attach_vocab.py babylm10M_shuffled
"""
import random
import sys
from pathlib import Path

import torch

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import babylm_train as B  # noqa: E402
import live_train as L  # noqa: E402

for name in sys.argv[1:]:
    path = L.CKPT / f"{name}.pt"
    ck = torch.load(path)
    if ck.get("vocab"):
        print(name, "already has a vocabulary")
        continue
    train = B.lines("train")
    blocks = [train[i:i + 100] for i in range(0, len(train), 100)]
    random.Random(11).shuffle(blocks)
    train = [s for b in blocks for s in b]
    vocab = L.build_vocab(train, 30000)
    assert len(vocab) == ck["state"]["embed.weight"].shape[0]
    ck["vocab"], ck.setdefault("config", {})["layers"] = vocab, 2
    torch.save(ck, path)
    print(name, "vocabulary attached", len(vocab))
