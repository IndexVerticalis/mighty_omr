import json
from pathlib import Path
from collections import defaultdict
from .class_mapper import ClassMapper

class OBBExtractor:
    def __init__(self, data_root, class_mapper: ClassMapper):
        self.data_root = Path(data_root)
        self.class_mapper = class_mapper
        self.train_json = self.data_root / 'deepscores_train.json'
        self.test_json = self.data_root / 'deepscores_test.json'

    def extract(self, output_dir):
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        for split in ('train', 'test'):
            json_file = getattr(self, f'{split}_json')
            data = self._load_and_filter(json_file)
            out_path = output_dir / f'{split}_data_obb.json'
            with open(out_path, 'w') as f:
                json.dump(data, f, indent=2)
        self._save_class_names(output_dir)

    def _load_and_filter(self, json_file):
        with open(json_file) as f:
            raw = json.load(f)
        
        images = raw.get('images', {})
        if isinstance(images, list):
            new_images = {}
            for img in images:
                img_id = img.get('id') or img.get('image_id')
                if img_id is not None:
                    new_images[str(img_id)] = img
            images = new_images

        annotations = raw.get('annotations', {})
        if isinstance(annotations, list):
            new_anns = {}
            for ann in annotations:
                ann_id = ann.get('id')
                if ann_id is not None:
                    new_anns[str(ann_id)] = ann
            annotations = new_anns

        img_to_anns = defaultdict(list)
        for ann in annotations.values():
            img_id = ann.get('img_id')
            if not img_id:
                continue
            cat_id = int(ann['cat_id'][0])
            if cat_id not in self.class_mapper.selected_ids:
                continue
            obb = ann.get('o_bbox')
            if not obb or len(obb) != 8:
                continue
            cont_id = self.class_mapper.contiguous_mapping[cat_id]
            obj = {'obb': [float(x) for x in obb], 'category_id': cont_id, 'orig_cat_id': cat_id}
            img_to_anns[str(img_id)].append(obj)

        result = []
        for img_id, img_info in images.items():
            if img_id not in img_to_anns:
                continue
            file_name = img_info.get('file_name') or img_info.get('filename')
            if not file_name:
                continue
            if not file_name.lower().endswith('.png'):
                file_name += '.png'
            result.append({
                'image_id': img_id,
                'file_name': file_name,
                'width': img_info.get('width', 0),
                'height': img_info.get('height', 0),
                'objects': img_to_anns[img_id]
            })
        return result
    
    def _save_class_names(self, output_dir):
        class_info = {
            'selected_ids': list(self.class_mapper.selected_ids),
            'id_to_name': {
                str(k): self.class_mapper.id_to_name.get(k, f'class_{k}')
                for k in self.class_mapper.selected_ids
            },
            'contiguous_mapping': {
                str(orig): cont
                for orig, cont in self.class_mapper.contiguous_mapping.items()
            }
        }
        out_path = output_dir / 'class_names.json'
        with open(out_path, 'w') as f:
            json.dump(class_info, f, indent=2)
        print(f'Saved class names to {out_path}')