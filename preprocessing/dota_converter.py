import json
import shutil
from pathlib import Path
from tqdm import tqdm

class DOTAConverter:
    def __init__(self, json_dir, output_dir, images_root=None):
        self.json_dir = Path(json_dir)
        self.output_dir = Path(output_dir)
        self.images_root = Path(images_root) if images_root else self._find_images_root()
        self.class_mapping = self._load_class_mapping()

    def _find_images_root(self):
        candidate = Path('data/raw/ds2_dense/images')
        if candidate.exists():
            return candidate
        raise FileNotFoundError('Images root not found')

    def _load_class_mapping(self):
        with open(self.json_dir / 'class_names.json') as f:
            info = json.load(f)
        return {int(k): v for k, v in info['contiguous_mapping'].items()}

    def convert(self):
        self.output_dir.mkdir(parents=True, exist_ok=True)
        images_dir = self.output_dir / 'images'
        images_dir.mkdir(exist_ok=True)
        for split in ('train', 'test'):
            json_file = self.json_dir / f'{split}_data_obb.json'
            if not json_file.exists():
                continue
            label_dir = self.output_dir / 'labels' / split
            label_dir.mkdir(parents=True, exist_ok=True)
            with open(json_file) as f:
                data = json.load(f)
            for item in tqdm(data, desc=f'Converting {split}'):
                img_name = Path(item['file_name']).name
                src_img = self.images_root / img_name
                dst_img = images_dir / img_name
                if src_img.exists() and not dst_img.exists():
                    shutil.copy2(src_img, dst_img)
                self._write_dota_label(label_dir, item)
        print(f'DOTA dataset created at {self.output_dir}')

    def _write_dota_label(self, label_dir, item):
        img_stem = Path(item['file_name']).stem
        label_path = label_dir / f'{img_stem}.txt'
        with open(label_path, 'w') as f:
            for obj in item['objects']:
                cont_id = self.class_mapping.get(obj['orig_cat_id'])
                if cont_id is None:
                    continue
                coords = ' '.join(str(int(c)) for c in obj['obb'])
                f.write(f'{coords} class_{cont_id} 0\n')