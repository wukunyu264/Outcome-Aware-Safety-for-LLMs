#!/usr/bin/env python3
import argparse
import json
import os
import random
from typing import List, Tuple

import pandas as pd


def load_json_array(json_path: str) -> List[dict]:
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"Expect a JSON array, got {type(data)} at {json_path}")
    return data


def to_prompt_response_rows(records: List[dict]) -> List[Tuple[str, str]]:
    rows: List[Tuple[str, str]] = []
    for r in records:
        prompt = r.get("request")
        response = r.get("response")
        if prompt is None or response is None:
            continue
        rows.append((str(prompt), str(response)))
    return rows


def main():
    parser = argparse.ArgumentParser(description="Convert JSON array to parquet - supports SFT and RL modes")
    parser.add_argument("--input", required=True, help="Input JSON file path (array of objects with request/response)")
    parser.add_argument("--output_dir", required=True, help="Output directory to save train.parquet and val.parquet")
    parser.add_argument("--val_ratio", type=float, default=0.02, help="Validation split ratio (default: 0.02, set to 0 to skip validation set)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for shuffling")
    parser.add_argument("--no_shuffle", action="store_true", help="Disable shuffling before split")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    records = load_json_array(args.input)
    rows = to_prompt_response_rows(records)
    if not rows:
        raise RuntimeError("No valid (request, response) pairs found")

    if not args.no_shuffle:
        random.seed(args.seed)
        random.shuffle(rows)

    n_total = len(rows)
    
    if args.val_ratio <= 0:
        # No validation set - all data goes to training
        train_rows = rows
        train_df = pd.DataFrame(train_rows, columns=["prompt", "response"])
        train_out = os.path.join(args.output_dir, "train.parquet")
        train_df.to_parquet(train_out, index=False)
        print(f"Saved train: {train_out}  ({len(train_df)})")
        print("No validation set created (val_ratio <= 0)")
    else:
        # Create both training and validation sets
        n_val = max(1, int(n_total * args.val_ratio))
        n_train = n_total - n_val

        train_rows = rows[:n_train]
        val_rows = rows[n_train:]

        train_df = pd.DataFrame(train_rows, columns=["prompt", "response"])
        val_df = pd.DataFrame(val_rows, columns=["prompt", "response"])

        train_out = os.path.join(args.output_dir, "train.parquet")
        val_out = os.path.join(args.output_dir, "val.parquet")

        train_df.to_parquet(train_out, index=False)
        val_df.to_parquet(val_out, index=False)

        print(f"Saved train: {train_out}  ({len(train_df)})")
        print(f"Saved   val: {val_out}    ({len(val_df)})")


if __name__ == "__main__":
    main()

