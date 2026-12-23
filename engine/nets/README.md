# remora.rnn

The network that `embed.cmake` builds into the engine: (768 -> 768) x 2 -> 8 output buckets. `REMORA_NET=<file>` overrides it at run time.

Trained for 10 epochs with `engine/train/gpu_trainer.py` on 252 million positions:

- 148 million from Remora's own self-play (`engine/train/datagen.cpp`), scored by earlier Remora networks.
- 104 million from the Leela Chess Zero project (29 `training-run1-test80` files, converted by `engine/train/lc0_convert.cpp`), with their scores mapped onto Remora's scale.

No Stockfish games or evaluations were used.

Contains information from the [Leela Chess Zero training data](https://storage.lczero.org/files/training_data/), which is made available under the [Open Database License (ODbL) 1.0](https://opendatacommons.org/licenses/odbl/1-0/). Rights in its individual contents are licensed under the [Database Contents License 1.0](https://opendatacommons.org/licenses/dbcl/1-0/).
