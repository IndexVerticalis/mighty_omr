# pipeline.py
from pathlib import Path
from typing import List, Optional
from .class_mapper import ClassMapper
from .obb_extractor import OBBExtractor
from .dota_converter import DOTAConverter
from .yolo_converter import YOLOConverter
from .config_generator import ConfigGenerator
import json, os, shutil, random
from tqdm import tqdm

class PreprocessingPipeline:
    def __init__(
        self,
        data_root: str = None,
        output_base: str = 'data',
        images_root: str = None,
        shard_list: Optional[List[str]] = None,
        num_val_images: int = 5000,
        seed: int = 42
    ):
        self.data_root = Path(data_root) if data_root else None
        self.output_base = Path(output_base)
        self.images_root = images_root
        self.shard_list = [Path(p) for p in shard_list] if shard_list else None
        self.num_val_images = num_val_images
        self.seed = seed

    def run(self):
        if self.shard_list:
            self._run_shard_mode()
        else:
            self._run_dense_mode()

    def _run_dense_mode(self):
        mapper = ClassMapper(self.data_root / 'deepscores_train.json')
        extractor = OBBExtractor(self.data_root, mapper)
        obb_dir = self.output_base / 'processed/obb_all_classes'
        extractor.extract(obb_dir)

        dota_conv = DOTAConverter(obb_dir, self.output_base / 'dota_format', self.images_root)
        dota_conv.convert()

        yolo_conv = YOLOConverter(self.output_base / 'dota_format', self.output_base / 'yolo_obb_dataset')
        yolo_conv.convert()

        conf_gen = ConfigGenerator(obb_dir / 'class_names.json', self.output_base / 'yolo_obb_dataset')
        conf_gen.generate()
        print('Dense preprocessing pipeline completed.')

    def _run_shard_mode(self):
        import yaml
        if not self.shard_list:
            raise ValueError("Shard list is empty")

        yolo_root = self.output_base / 'yolo_obb_dataset'
        train_img_dir = yolo_root / 'images' / 'train'
        test_img_dir = yolo_root / 'images' / 'test'
        train_lbl_dir = yolo_root / 'labels' / 'train'
        test_lbl_dir = yolo_root / 'labels' / 'test'
        for d in [train_img_dir, test_img_dir, train_lbl_dir, test_lbl_dir]:
            d.mkdir(parents=True, exist_ok=True)

        train_shards = [p for p in self.shard_list if 'train' in p.name]
        test_shards  = [p for p in self.shard_list if 'test' in p.name]
        if not train_shards or not test_shards:
            raise ValueError("Shard list must contain at least one train and one test shard")

        mapper = ClassMapper(str(train_shards[0]))
        selected_ids = mapper.selected_ids
        contiguous_mapping = mapper.contiguous_mapping
        id_to_name = mapper.id_to_name
        images_src = self._find_images_root()

        for shard_path in tqdm(train_shards, desc='Processing train shards'):
            self._process_shard(shard_path, images_src, train_img_dir, train_lbl_dir, selected_ids, contiguous_mapping)

        for shard_path in tqdm(test_shards, desc='Processing test shards'):
            self._process_shard(shard_path, images_src, test_img_dir, test_lbl_dir, selected_ids, contiguous_mapping)

        all_test_images = sorted(test_img_dir.iterdir())
        random.seed(self.seed)
        val_images = random.sample(all_test_images, min(self.num_val_images, len(all_test_images)))
        val_img_dir = yolo_root / 'images' / 'val_random'
        val_lbl_dir = yolo_root / 'labels' / 'val_random'
        val_img_dir.mkdir(parents=True, exist_ok=True)
        val_lbl_dir.mkdir(parents=True, exist_ok=True)
        for img_file in tqdm(val_images, desc='Creating random val subset'):
            shutil.move(str(img_file), str(val_img_dir / img_file.name))
            lbl_file = test_lbl_dir / (img_file.stem + '.txt')
            if lbl_file.exists():
                shutil.move(str(lbl_file), str(val_lbl_dir / lbl_file.name))

        class_info = {
            'selected_ids': list(selected_ids),
            'id_to_name': {str(k): v for k, v in id_to_name.items()},
            'contiguous_mapping': {str(k): v for k, v in contiguous_mapping.items()}
        }
        with open(self.output_base / 'class_names.json', 'w') as f:
            json.dump(class_info, f)

        yaml_path = yolo_root / 'data.yaml'
        gen = ConfigGenerator(self.output_base / 'class_names.json', output_dir=str(yolo_root))
        gen.generate()
        with open(yaml_path) as f:
            cfg = yaml.safe_load(f)
        cfg['val'] = 'images/val_random'
        with open(yaml_path, 'w') as f:
            yaml.dump(cfg, f, default_flow_style=False, sort_keys=False)

        print(f"Shard preprocessing completed. Dataset saved to {yolo_root}")

    def _process_shard(self, shard_path, images_src, img_dir, lbl_dir, selected_ids, contiguous_mapping):
        with open(shard_path) as f:
            data = json.load(f)

        images = data.get('images', {})
        if isinstance(images, list):
            images = {str(img.get('id') or img.get('image_id')): img for img in images}
        else:
            images = {str(k): v for k, v in images.items()}

        annotations = data.get('annotations', {})
        if isinstance(annotations, list):
            annotations = {ann['id']: ann for ann in annotations}

        img_to_anns = {}
        for ann in annotations.values():
            img_id = ann.get('img_id')
            if not img_id:
                continue
            cat_id = int(ann['cat_id'][0])
            if cat_id not in selected_ids:
                continue
            obb = ann.get('o_bbox')
            if not obb or len(obb) != 8:
                continue
            cont_id = contiguous_mapping[cat_id]
            img_to_anns.setdefault(str(img_id), []).append((obb, cont_id))

        for img_id, img_info in images.items():
            if img_id not in img_to_anns:
                continue
            file_name = img_info.get('filename') or img_info.get('file_name')
            if not file_name:
                continue
            src_img = images_src / file_name
            if not src_img.exists():
                continue

            dst_img = img_dir / file_name
            if not dst_img.exists():
                os.symlink(src_img, dst_img)

            w, h = img_info.get('width', 0), img_info.get('height', 0)
            if w == 0 or h == 0:
                continue
            label_path = lbl_dir / (Path(file_name).stem + '.txt')
            with open(label_path, 'w') as lf:
                for obb, cont_id in img_to_anns[img_id]:
                    norm = []
                    for i, c in enumerate(obb):
                        norm.append(c / w if i % 2 == 0 else c / h)
                    lf.write(f"{cont_id} " + " ".join(f"{x:.6f}" for x in norm) + "\n")

    def _find_images_root(self):
        if self.images_root:
            return Path(self.images_root)
        candidate = Path('/kaggle/input/datasets/joshuastiller/deepscoresv2/ds2_complete/images')
        if candidate.exists():
            return candidate
        raise FileNotFoundError("Images root not found. Please set images_root parameter.")