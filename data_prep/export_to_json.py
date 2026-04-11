# data_prep/export_to_json.py
import json
import argparse
from pathlib import Path
from class_mapping import SELECTED_CLASS_IDS, get_original_id_to_contiguous, ID_TO_NAME

def load_annotations(json_path):
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # Нормализуем images: если список, превращаем в словарь {id: image_info}
    images = data.get('images', {})
    if isinstance(images, list):
        new_images = {}
        for img in images:
            img_id = img.get('id') or img.get('image_id')
            if img_id is not None:
                new_images[str(img_id)] = img
        images = new_images
    
    # Нормализуем annotations: если список, превращаем в словарь {id: annotation}
    annotations = data.get('annotations', {})
    if isinstance(annotations, list):
        new_anns = {}
        for ann in annotations:
            ann_id = ann.get('id')
            if ann_id is not None:
                new_anns[str(ann_id)] = ann
        annotations = new_anns
    
    data['images'] = images
    data['annotations'] = annotations
    return data

def filter_and_convert_obb(ann_data, selected_ids, id_to_contiguous):
    result = []
    images_dict = ann_data.get('images', {})
    annotations_dict = ann_data.get('annotations', {})

    img_to_anns = {}
    for ann in annotations_dict.values():
        img_id = ann.get('img_id')
        if img_id is None:
            continue
        cat_id_str = ann.get('cat_id', [''])[0]
        try:
            orig_cat_id = int(cat_id_str)
        except (ValueError, TypeError):
            continue
        if orig_cat_id not in selected_ids:
            continue

        o_bbox = ann.get('o_bbox')
        if not o_bbox or len(o_bbox) != 8:
            continue

        obj = {
            'obb': [float(x) for x in o_bbox],
            'category_id': id_to_contiguous[orig_cat_id],
            'orig_cat_id': orig_cat_id
        }
        img_to_anns.setdefault(str(img_id), []).append(obj)

    for img_id, img_info in images_dict.items():
        if img_id not in img_to_anns:
            continue
        file_name = img_info.get('file_name', '')
        result.append({
            'image_id': img_id,
            'file_name': file_name,
            'width': img_info.get('width', 0),
            'height': img_info.get('height', 0),
            'objects': img_to_anns[img_id]
        })
    return result

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_root', required=True, help='Путь к ds2_dense')
    parser.add_argument('--output_dir', default='../data/processed/obb_all_classes')
    args = parser.parse_args()

    data_root = Path(args.data_root)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_json = data_root / 'deepscores_train.json'
    test_json = data_root / 'deepscores_test.json'

    if not train_json.exists() or not test_json.exists():
        print(f"Ошибка: не найден {train_json} или {test_json}")
        return

    train_raw = load_annotations(train_json)
    test_raw = load_annotations(test_json)

    id_to_cont = get_original_id_to_contiguous()
    print(f"Всего классов в экспорте: {len(SELECTED_CLASS_IDS)}")

    train_data = filter_and_convert_obb(train_raw, SELECTED_CLASS_IDS, id_to_cont)
    test_data = filter_and_convert_obb(test_raw, SELECTED_CLASS_IDS, id_to_cont)

    with open(output_dir / 'train_data_obb.json', 'w', encoding='utf-8') as f:
        json.dump(train_data, f, indent=2, ensure_ascii=False)
    with open(output_dir / 'test_data_obb.json', 'w', encoding='utf-8') as f:
        json.dump(test_data, f, indent=2, ensure_ascii=False)

    class_info = {
        'selected_ids': list(SELECTED_CLASS_IDS),
        'id_to_name': {str(k): ID_TO_NAME[k] for k in SELECTED_CLASS_IDS},
        'contiguous_mapping': {str(orig): cont for orig, cont in id_to_cont.items()}
    }
    with open(output_dir / 'class_names.json', 'w', encoding='utf-8') as f:
        json.dump(class_info, f, indent=2)

    print(f"Сохранено: train {len(train_data)} изображений, test {len(test_data)} изображений")

if __name__ == '__main__':
    main()