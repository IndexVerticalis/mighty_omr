import json
from pathlib import Path

def load_categories_from_json(json_path, filter_annotation_set='deepscores', exclude_names=None):
    if exclude_names is None:
        exclude_names = {'background', 'unknown'}
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    categories = data.get('categories', {})
    id_to_name = {}
    for cat_id_str, cat_info in categories.items():
        cat_id = int(cat_id_str)
        name = cat_info.get('name')
        annotation_set = cat_info.get('annotation_set', 'deepscores')
        if annotation_set == filter_annotation_set and name and name not in exclude_names:
            id_to_name[cat_id] = name
    return id_to_name

def get_present_ids(json_path, candidate_ids):
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    anns = data.get('annotations', {})
    present = set()
    for ann in anns.values():
        cat_id_str = ann['cat_id'][0]
        try:
            cat_id = int(cat_id_str)
            if cat_id in candidate_ids:
                present.add(cat_id)
        except ValueError:
            continue
    return present

JSON_PATH = Path(__file__).parent.parent / 'data/raw/ds2_dense/deepscores_train.json'

ID_TO_NAME_ALL = load_categories_from_json(JSON_PATH)
ALL_IDS = set(ID_TO_NAME_ALL.keys())
print(f"Всего объявлено классов: {len(ALL_IDS)}")

PRESENT_IDS = get_present_ids(JSON_PATH, ALL_IDS)
print(f"Из них присутствует в аннотациях: {len(PRESENT_IDS)}")

EXCLUDE_IDS = set()
SELECTED_CLASS_IDS = PRESENT_IDS - EXCLUDE_IDS

ID_TO_NAME = {cid: ID_TO_NAME_ALL[cid] for cid in SELECTED_CLASS_IDS}
NAME_TO_ID = {v: k for k, v in ID_TO_NAME.items()}

def get_class_names():
    sorted_ids = sorted(SELECTED_CLASS_IDS)
    return [ID_TO_NAME[cid] for cid in sorted_ids]

def get_original_id_to_contiguous():
    sorted_ids = sorted(SELECTED_CLASS_IDS)
    return {orig_id: idx for idx, orig_id in enumerate(sorted_ids)}

if __name__ == '__main__':
    print(f"Итоговое количество классов для обучения: {len(SELECTED_CLASS_IDS)}")
    print("Первые 5 классов:")
    for cid in sorted(SELECTED_CLASS_IDS)[:5]:
        print(f"  {cid}: {ID_TO_NAME[cid]}")