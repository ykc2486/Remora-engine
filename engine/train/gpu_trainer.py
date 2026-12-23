"""Trains a Remora network on a GPU: the same maths, data and checkpoints as trainer.cpp.

    python gpu_trainer.py train|resume OUT.rnn DATA... [options]

Either trainer can resume the other's OUT.rnn.ckpt. Needs PyTorch and room for the whole data set in
GPU memory (32 bytes per position). Networks with one king bucket only: more buckets lost matches.
"""

from __future__ import annotations

import argparse
import math
import os
import struct
import time
from pathlib import Path

import numpy as np
import torch

FEATURES, TILE = 768, 32
QA, QB, EVAL_SCALE, WEIGHT_LIMIT = 255, 64, 400, 1.98
BETA1, BETA2, EPSILON, DECAY = 0.9, 0.999, 1e-8, 0.01
HALF_SCALE = 128  # lifts gradients well into the range of 16-bit floats, with room for the sums
DECODED_TOGETHER = 1 << 17  # positions; decoding many batches at once saves GPU calls


class Model:
    """All trainable numbers as one vector: features [768][H], bias [H], outputs [O][2H], 32 output biases."""

    def __init__(self, hidden: int, outputs: int, device: str) -> None:
        self.hidden, self.outputs, self.steps = hidden, outputs, 0
        self.rows = FEATURES + 1 + 2 * outputs
        self.large = torch.float16 if device.startswith("cuda") else torch.float32  # products only
        size = self.rows * hidden + TILE
        rng = torch.Generator().manual_seed(20261222)
        self.unrounded = torch.rand(size, generator=rng) * 2 - 1
        self.unrounded[: FEATURES * hidden] *= 0.1
        self.unrounded[FEATURES * hidden : (FEATURES + 1) * hidden] = 0.25
        self.unrounded[(FEATURES + 1) * hidden :] /= math.sqrt(hidden)
        self.scale = torch.full((size,), float(QA))  # of the integers in the file
        self.scale[(FEATURES + 1) * hidden :] = QB
        self.scale[-TILE:] = QA * QB
        self.mean, self.variance = torch.zeros(size), torch.zeros(size)
        for name in ("unrounded", "scale", "mean", "variance"):
            setattr(self, name, getattr(self, name).to(device))
        self.round_weights()

    def round_weights(self) -> None:
        self.weights = torch.round(self.unrounded * self.scale) * (1 / self.scale)

    def split(self, flat: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Views of the feature weights, their bias, the output weights and the output biases."""
        h = self.hidden
        features, bias, outputs, output_bias = flat.split(
            [FEATURES * h, h, 2 * self.outputs * h, TILE]
        )
        return features.view(FEATURES, h), bias, outputs.view(self.outputs, 2 * h), output_bias

    def loss(self, batch: Batch, gradient: torch.Tensor | None = None) -> torch.Tensor:
        """Mean squared error of the expected score; fills `gradient` if given."""
        features, bias, outputs, output_bias = self.split(self.weights)
        size = len(batch.target)
        active = batch.active.view(2 * size, FEATURES).to(self.large)
        hidden = (active @ features.to(self.large)).float() + bias
        hidden = hidden.clamp_(0, 1).view(size, 2 * self.hidden)
        squared, output = hidden * hidden, outputs[batch.bucket]
        expected = torch.sigmoid((squared * output).sum(1) + output_bias[batch.bucket])
        miss = expected - batch.target
        if gradient is not None:
            error = (2 * miss * expected * (1 - expected)).unsqueeze(1)
            to_features, to_bias, to_outputs, to_output_bias = self.split(gradient)
            chosen = torch.nn.functional.one_hot(batch.bucket, TILE).float()
            to_output_bias.copy_((chosen * error).sum(0))
            torch.mm(chosen[:, : self.outputs].T, squared * error, out=to_outputs)
            # Clamped neurons get none: at 0 because `hidden` is 0, at 1 by the comparison.
            delta = (2 * error * hidden * output * (hidden < 1)).view(2 * size, self.hidden)
            torch.sum(delta, 0, out=to_bias)
            to_features.copy_(active.T @ (delta * HALF_SCALE).to(self.large)).div_(HALF_SCALE)
            gradient.div_(size)
        return (miss * miss).mean()

    def step(self, gradient: torch.Tensor, rate: float) -> None:
        """One Adam update with decoupled weight decay."""
        self.steps += 1
        self.mean.mul_(BETA1).add_(gradient, alpha=1 - BETA1)
        self.variance.mul_(BETA2).addcmul_(gradient, gradient, value=1 - BETA2)
        spread = (self.variance / (1 - BETA2**self.steps)).sqrt_().add_(EPSILON)
        self.unrounded.mul_(1 - rate * DECAY)
        self.unrounded.addcdiv_(self.mean, spread, value=-rate / (1 - BETA1**self.steps))
        self.unrounded.clamp_(-WEIGHT_LIMIT, WEIGHT_LIMIT)
        self.round_weights()

    # Checkpoints store tiles of 32 neurons, each with its part of every row.
    def _to_tiles(self, flat: torch.Tensor) -> bytes:
        body = flat[:-TILE].view(self.rows, -1, TILE).transpose(0, 1).reshape(-1)
        return torch.cat([body, flat[-TILE:]]).cpu().numpy().astype("<f4").tobytes()

    def _from_tiles(self, data: np.ndarray, device: str) -> torch.Tensor:
        flat = torch.from_numpy(data.copy())
        body = flat[:-TILE].view(-1, self.rows, TILE).transpose(0, 1).reshape(-1)
        return torch.cat([body, flat[-TILE:]]).to(device)

    def save(self, path: str, epoch: int) -> None:
        with open(path + ".tmp", "wb") as out:
            out.write(b"RMRACKP1")
            out.write(struct.pack("<5q", self.hidden, 1, self.outputs, epoch, self.steps))
            for flat in (self.unrounded, self.mean, self.variance):
                out.write(self._to_tiles(flat))
        os.replace(path + ".tmp", path)

    @staticmethod
    def load(path: str, device: str) -> tuple[Model, int]:
        raw = Path(path).read_bytes()
        hidden, buckets, outputs, epoch, steps = struct.unpack("<5q", raw[8:48])
        if raw[:8] != b"RMRACKP1" or buckets != 1:
            raise SystemExit(f"{path} is not a checkpoint with one king bucket")
        model = Model(hidden, outputs, device)
        arrays = np.frombuffer(raw, "<f4", offset=48).reshape(3, -1)
        model.unrounded, model.mean, model.variance = (
            model._from_tiles(a, device) for a in arrays
        )
        model.steps = steps
        model.round_weights()
        return model, epoch

    def write_network(self, path: str) -> None:
        integers = torch.round(self.weights.double() * self.scale).long().cpu().numpy()
        limits = [(FEATURES * self.hidden, 505), (self.hidden, 16000), (None, 127)]
        at = 0
        for size, limit in limits:
            part = integers[at : at + size] if size else integers[at:-TILE]
            if abs(part).max() > limit:
                raise SystemExit("weights out of range, network not saved")
            at += size or 0
        with open(path, "wb") as out:
            out.write(b"RMRA" + struct.pack("<4I", 1, self.hidden, 1, self.outputs) + bytes(64))
            out.write(integers[:-TILE].astype("<i2").tobytes())
            out.write(integers[-TILE:][: self.outputs].astype("<i4").tobytes())


class Batch:
    """Decoded positions: `active` is [positions][side to move, opponent][768] zeros and ones."""

    def __init__(self, active: torch.Tensor, bucket: torch.Tensor, target: torch.Tensor) -> None:
        self.active, self.bucket, self.target = active, bucket, target

    def part(self, begin: int, end: int) -> Batch:
        return Batch(self.active[begin:end], self.bucket[begin:end], self.target[begin:end])


def pieces_of(records: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Occupancy and piece codes (PNBRQKpnbrqk) by square, a1 first."""
    shifts = torch.arange(8, device=records.device, dtype=torch.uint8)
    occupied = ((records[:, :8, None] >> shifts) & 1).view(-1, 64)
    codes = torch.stack([records[:, 8:24] & 15, records[:, 8:24] >> 4], 2).view(-1, 32).long()
    # Damaged records may hold more than 32 pieces.
    piece = codes.gather(1, (occupied.long().cumsum(1) - 1).clamp_(0, 31))
    square = torch.arange(64, device=records.device)
    piece = torch.where(piece == 12, torch.where(square < 8, 3, 9), piece)  # rook that may castle
    piece = torch.where(piece == 13, torch.where(square < 32, 0, 6), piece)  # en passant pawn
    return occupied, piece


def decode(records: torch.Tensor, outputs: int, result_weight: float) -> Batch:
    occupied, piece = pieces_of(records)
    square = torch.arange(64, device=records.device)
    black_to_move = (records[:, 26] & 1).bool()
    sides = []
    for king, flip_ranks, plane in ((5, 0, piece), (11, 56, (piece + 6) % 12)):
        king_square = ((piece == king) & occupied.bool()).int().argmax(1, keepdim=True)
        flip = torch.where(king_square % 8 >= 4, flip_ranks ^ 7, flip_ranks)
        active = torch.zeros(len(records), FEATURES, dtype=torch.uint8, device=records.device)
        sides.append(active.scatter_(1, 64 * plane + (square ^ flip), occupied))
    white, black = sides
    swap = black_to_move[:, None]
    active = torch.stack([torch.where(swap, black, white), torch.where(swap, white, black)], 1)
    score = records[:, 24:26].contiguous().view(torch.int16).squeeze(1).float()
    result = (records[:, 26] >> 1).float() / 2
    target = result_weight * result + (1 - result_weight) * torch.sigmoid(score / EVAL_SCALE)
    return Batch(active, (occupied.long().sum(1) - 2) * outputs // 32, target)


def load_data(paths: list[str], device: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Training and validation records (one game in 64) on the GPU, without the damaged ones."""
    files = [np.memmap(path, np.uint8, "r") for path in paths]
    files = [data[: len(data) // 32 * 32].reshape(-1, 32) for data in files]
    training = torch.empty(sum(map(len, files)), 32, dtype=torch.uint8, device=device)
    size, validation = 0, []
    for records in files:
        for at in range(0, len(records), 1 << 20):
            part = torch.from_numpy(np.array(records[at : at + (1 << 20)])).to(device)
            occupied, piece = pieces_of(part)
            kings = [((piece == k) & occupied.bool()).sum(1) == 1 for k in (5, 11)]
            sound = kings[0] & kings[1] & (occupied.sum(1) <= 32) & (part[:, 26] <= 5)
            part = part[sound & ((piece < 14) | (occupied == 0)).all(1)]
            held_out = part[:, 28] % 64 == 0  # the lowest byte of the game number decides
            chosen = part[~held_out]
            training[size : size + len(chosen)] = chosen
            size += len(chosen)
            validation.append(part[held_out])
    return training[:size], torch.cat(validation)


def validation_loss(model: Model, records: torch.Tensor, result_weight: float) -> float:
    total = torch.zeros((), dtype=torch.double, device=records.device)
    for part in records.split(16384):
        total += model.loss(decode(part, model.outputs, result_weight)).double() * len(part)
    return float(total) / len(records)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=["train", "resume"])
    parser.add_argument("out")
    parser.add_argument("data", nargs="+")
    parser.add_argument("--hidden", type=int, default=512, help="a multiple of 32")
    parser.add_argument("--outputs", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch", type=int, default=2048)
    parser.add_argument("--rate", type=float, default=0.001)
    parser.add_argument("--result-weight", type=float, default=0.1)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.hidden % TILE or args.hidden > 1024:
        parser.error("--hidden must be a multiple of 32, at most 1024")

    if args.command == "resume":
        model, first = Model.load(args.out + ".ckpt", args.device)
    else:
        model, first = Model(args.hidden, args.outputs, args.device), 0
    training, validation = load_data(args.data, args.device)
    batches = len(training) // args.batch
    print(f"{len(training)} training and {len(validation)} validation positions", flush=True)
    before = validation_loss(model, validation, args.result_weight)
    print(f"epoch {first}: validation loss {before:.6f}", flush=True)

    gradient = torch.zeros_like(model.weights)
    together = max(1, DECODED_TOGETHER // args.batch)
    for epoch in range(first, args.epochs):
        start, total = time.monotonic(), torch.zeros((), dtype=torch.double, device=args.device)
        torch.manual_seed(epoch)
        # Shuffled in main memory, because doing it on the GPU takes several times the room of the result.
        order = torch.randperm(len(training), dtype=torch.int32)[: batches * args.batch]
        order = order.to(args.device)
        for i in range(batches):
            j = i % together
            if j == 0:
                chosen = order[i * args.batch : (i + together) * args.batch]
                decoded = decode(training[chosen], model.outputs, args.result_weight)
            total += model.loss(decoded.part(j * args.batch, (j + 1) * args.batch), gradient)
            # Cosine from the full rate down to a hundredth of it.
            done = (epoch + i / batches) / args.epochs
            model.step(gradient, args.rate * (0.01 + 0.99 * (1 + math.cos(math.pi * done)) / 2))
        mean = float(total) / batches  # waits for the GPU
        speed = batches * args.batch / (time.monotonic() - start)
        after = validation_loss(model, validation, args.result_weight)
        print(
            f"epoch {epoch + 1}: training loss {mean:.6f}, validation loss {after:.6f}, "
            f"{speed:.0f} positions/s",
            flush=True,
        )
        model.write_network(args.out)
        model.save(args.out + ".ckpt", epoch + 1)


if __name__ == "__main__":
    main()
