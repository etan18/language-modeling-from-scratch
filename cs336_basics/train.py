import os
import argparse
import math
from typing import Optional, BinaryIO, IO
from jaxtyping import Float, Bool

import torch

def save_checkpoint(model: torch.nn.Module, optimizer: torch.optim.Optimizer, iteration: int, out: str | os.PathLike | BinaryIO | IO[bytes]):
    checkpoint = {
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'iteration': iteration
    }
    torch.save(checkpoint, out)

def load_checkpoint(src: str | os.PathLike | BinaryIO | IO[bytes], model: torch.nn.Module, optimizer: torch.optim.Optimizer):
    checkpoint = torch.load(src)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    return checkpoint['iteration']

def main():
    parser = argparse.ArgumentParser(description="Basic training script.")

    parser.add_argument('-d', '--data-dir', required=True, type=str, help="Directory path containing data.")
    parser.add_argument('-c', '--checkpoint', type=str, help="Directory path to save/load model checkpoints.")
    parser.add_argument("-hp", "--hyperparams", nargs="+", help="Hyperparameters for model.")

if __name__ == "__main__":
    main()