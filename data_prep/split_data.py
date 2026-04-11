import json
import random
import argparse
from pathlib import Path

def split_data(input_json, output_dir, val_ratio=0.2, seed=42):
    random.seed(seed)
    with open(input_json, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    n = len(data)
    indices = list(range(n))
    random.shuffle(indices)
    val_size = int(n * val_ratio)
    val_indices = set(indices[:val_size])
    
    train_split = [data[i] for i in range(n) if i not in val_indices]
    val_split = [data[i] for i in range(n) if i in val_indices]
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    with open(output_dir / 'train_split.json', 'w', encoding='utf-8') as f:
        json.dump(train_split, f, indent=2)
    with open(output_dir / 'val_split.json', 'w', encoding='utf-8') as f:
        json.dump(val_split, f, indent=2)
    
    print(f"Train: {len(train_split)}, Val: {len(val_split)}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=str, default='data/processed/train_data.json')
    parser.add_argument('--output_dir', type=str, default='data/processed')
    parser.add_argument('--val_ratio', type=float, default=0.2)
    args = parser.parse_args()
    
    split_data(args.input, args.output_dir, args.val_ratio)