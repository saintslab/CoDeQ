"""Separate ImageNet launch defaults; training/checkpoints use codeq.train.run."""
from train import main


if __name__ == "__main__":
    main(imagenet=True)
