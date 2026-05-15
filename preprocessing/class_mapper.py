import json
from pathlib import Path

class ClassMapper:
    def __init__(self, json_path, filter_annotation_set='deepscores', exclude_names=None):
        self.json_path = json_path
        self.filter_annotation_set = filter_annotation_set
        self.exclude_names = exclude_names or {'background', 'unknown'}
        self.selected_ids = set()
        self.id_to_name = {}
        self.contiguous_mapping = {}
        self._load()

    def _load(self):
        with open(self.json_path) as f:
            data = json.load(f)
        categories = data['categories']
        for cat_id_str, cat_info in categories.items():
            cat_id = int(cat_id_str)
            name = cat_info.get('name')
            ann_set = cat_info.get('annotation_set', 'deepscores')
            if ann_set == self.filter_annotation_set and name and name not in self.exclude_names:
                self.id_to_name[cat_id] = name
        annotations = data['annotations']
        present = set()
        for ann in annotations.values():
            cat_id_str = ann['cat_id'][0]
            try:
                cid = int(cat_id_str)
                if cid in self.id_to_name:
                    present.add(cid)
            except ValueError:
                continue
        self.selected_ids = present
        sorted_ids = sorted(self.selected_ids)
        self.contiguous_mapping = {orig: idx for idx, orig in enumerate(sorted_ids)}

    def get_contiguous_mapping(self):
        return self.contiguous_mapping