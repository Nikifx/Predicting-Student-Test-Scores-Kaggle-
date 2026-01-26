#!/usr/bin/env python3
import argparse, os
from student_scores.pipelines import run_train_all

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--target", default=None)
    args = p.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    run_train_all(args.data_dir, args.output_dir, target=args.target)

if __name__ == "__main__":
    main()
