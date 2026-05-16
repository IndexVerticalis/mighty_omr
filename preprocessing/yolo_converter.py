import shutil
from pathlib import Path
from PIL import Image

class YOLOConverter:
    def __init__(self, dota_root, output_root):
        self.dota_root = Path(dota_root)
        self.output_root = Path(output_root)

    def convert(self):
        if self.output_root.exists():
            shutil.rmtree(self.output_root)
        for split in ('train', 'test'):
            src_labels = self.dota_root / 'labels' / split
            if not src_labels.exists():
                continue
            dst_labels = self.output_root / 'labels' / split
            dst_images = self.output_root / 'images' / split
            dst_labels.mkdir(parents=True, exist_ok=True)
            dst_images.mkdir(parents=True, exist_ok=True)
            for txt_file in src_labels.glob('*.txt'):
                img_file = self.dota_root / 'images' / (txt_file.stem + '.png')
                if not img_file.exists():
                    print(f'Warning: missing image {img_file}')
                    continue
                shutil.copy2(img_file, dst_images / img_file.name)
                self._normalize(txt_file, img_file, dst_labels / txt_file.name)
        print(f'YOLO dataset created at {self.output_root}')

    def _normalize(self, label_path, image_path, out_path):
        try:
            with Image.open(image_path) as img:
                w, h = img.size
        except Exception as e:
            print(f"Warning: cannot open image {image_path}: {e}")
            return

        with open(label_path) as f:
            lines = f.readlines()

        out_lines = []
        for line in lines:
            parts = line.strip().split()
            if len(parts) != 10 or not parts[8].startswith('class_'):
                continue
            class_id = int(parts[8].split('_')[1])
            coords = [float(x) for x in parts[:8]]
            norm = []
            for i, c in enumerate(coords):
                norm.append(c / w if i % 2 == 0 else c / h)
            out_lines.append(f'{class_id} ' + ' '.join(f'{x:.6f}' for x in norm) + '\n')

        if out_lines:
            with open(out_path, 'w') as f:
                f.writelines(out_lines)