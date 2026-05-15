from pathlib import Path
from .class_mapper import ClassMapper
from .obb_extractor import OBBExtractor
from .dota_converter import DOTAConverter
from .yolo_converter import YOLOConverter
from .config_generator import ConfigGenerator

class PreprocessingPipeline:
    def __init__(self, data_root, output_base='data', images_root=None):
        self.data_root = Path(data_root)
        self.output_base = Path(output_base)
        self.images_root = images_root

    def run(self):
        # 1. Определение классов
        mapper = ClassMapper(self.data_root / 'deepscores_train.json')
        # 2. Экспорт OBB
        extractor = OBBExtractor(self.data_root, mapper)
        obb_dir = self.output_base / 'processed/obb_all_classes'
        extractor.extract(obb_dir)
        # 3. DOTA
        dota_conv = DOTAConverter(obb_dir, self.output_base / 'dota_format', self.images_root)
        dota_conv.convert()
        # 4. YOLO OBB
        yolo_conv = YOLOConverter(self.output_base / 'dota_format', self.output_base / 'yolo_obb_dataset')
        yolo_conv.convert()
        # 5. Конфигурация
        conf_gen = ConfigGenerator(obb_dir / 'class_names.json', self.output_base / 'yolo_obb_dataset')
        conf_gen.generate()
        print('Preprocessing pipeline completed.')