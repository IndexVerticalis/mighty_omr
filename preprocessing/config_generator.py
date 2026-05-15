import json
import yaml
from pathlib import Path

class ConfigGenerator:
    def __init__(self, class_names_json, output_dir='data/yolo_obb_dataset', data_root='./data/yolo_obb_dataset'):
        self.class_names_json = Path(class_names_json)
        self.output_dir = Path(output_dir)
        self.data_root = data_root

    def generate(self):
        with open(self.class_names_json) as f:
            info = json.load(f)
        names = {}
        for orig_str, cont in info['contiguous_mapping'].items():
            names[cont] = info['id_to_name'][orig_str]
        num_classes = len(names)
        yaml_data = {
            'path': self.data_root,
            'train': 'images/train',
            'val': 'images/test',
            'nc': num_classes,
            'names': names
        }
        out_path = self.output_dir / 'data.yaml'
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, 'w') as f:
            yaml.dump(yaml_data, f, default_flow_style=False, sort_keys=False, allow_unicode=True)
        print(f'Generated {out_path}')