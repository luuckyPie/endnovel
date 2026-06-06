import argparse
from train_cls import train
from test_cls import test


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, default="train", choices=["train", "test"])
    args = parser.parse_args()

    if args.mode == "train":
        train()
    else:
        test()


if __name__ == "__main__":
    main()