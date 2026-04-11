# convert_to_dota.py
import json
import os
import argparse
from pathlib import Path
from tqdm import tqdm

def convert_json_to_dota(json_file, output_label_dir):
    """Конвертирует один JSON-файл в папку с .txt-файлами для DOTA."""
    with open(json_file, 'r', encoding='utf-8') as f:
        data = json.load(f)

    class_mapping_path = Path(json_file).parent / 'class_names.json'
    if not class_mapping_path.exists():
        print(f"Ошибка: не найден {class_mapping_path}, который содержит contiguous_mapping")
        return
    
    with open(class_mapping_path, 'r') as f:
        class_info = json.load(f)
    
    # contiguous_mapping: {"orig_id_str": cont_id}
    # MMRotate ожидает классы в формате "class_0", "class_1", ...
    orig_to_contiguous = {int(k): v for k, v in class_info['contiguous_mapping'].items()}
    num_classes = len(orig_to_contiguous)
    class_names = [f"class_{i}" for i in range(num_classes)]
    print(f"Классов: {num_classes}")

    os.makedirs(output_label_dir, exist_ok=True)
    
    converted_count = 0
    
    for item in tqdm(data, desc=f"Конвертация {Path(json_file).stem}"):
        img_path = Path(item['file_name'])
        img_name = img_path.stem  # например, "lg-101766503886095953-aug-beethoven--page-2"
        
        label_file = Path(output_label_dir) / f"{img_name}.txt"
        with open(label_file, 'w', encoding='utf-8') as out_f:
            for obj in item['objects']:
                obb = obj['obb']
                orig_cat_id = obj['orig_cat_id']
                cont_id = orig_to_contiguous.get(orig_cat_id)
                if cont_id is None:
                    continue
                
                line = " ".join(str(int(coord)) for coord in obb) + f" class_{cont_id} 0\n"
                out_f.write(line)
        converted_count += 1
    
    print(f"Создано {converted_count} .txt-файлов в {output_label_dir}")

def main():
    parser = argparse.ArgumentParser(description='Конвертация OBB JSON в DOTA формат')
    parser.add_argument('--json_dir', type=str, required=True,
                        help='Путь к папке с JSON-файлами (train_data_obb.json, test_data_obb.json)')
    parser.add_argument('--output_dir', type=str, required=True,
                        help='Корневая папка для DOTA-данных (будет создана структура images/, labels/)')
    args = parser.parse_args()
    
    json_dir = Path(args.json_dir)
    output_dir = Path(args.output_dir)
    
    raw_images_dir = Path('data/raw/ds2_dense/images')
    
    images_dir = output_dir / 'images'
    images_dir.mkdir(parents=True, exist_ok=True)
    
    print("Копирование изображений...")
    for json_file in json_dir.glob('*_data_obb.json'):
        with open(json_file, 'r') as f:
            data = json.load(f)
        for item in tqdm(data, desc=f"Копирование {json_file.stem}"):
            src_img = raw_images_dir / Path(item['file_name']).name
            dst_img = images_dir / src_img.name
            if src_img.exists() and not dst_img.exists():
                import shutil
                shutil.copy2(src_img, dst_img)
    
    # Конвертируем аннотации
    for split in ['train', 'test']:
        json_file = json_dir / f'{split}_data_obb.json'
        if json_file.exists():
            label_dir = output_dir / f'labels/{split}'
            convert_json_to_dota(json_file, label_dir)
        else:
            print(f"Файл {json_file} не найден, пропускаем.")
    
    print(f"Готово! Структура DOTA создана в {output_dir}")
    print("  - images/ — все PNG")
    print("  - labels/train/ — .txt для train")
    print("  - labels/test/ — .txt для test")

if __name__ == '__main__':
    main()