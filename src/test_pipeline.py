import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from preprocessing import PreprocessingPipeline

DATA_ROOT = PROJECT_ROOT / 'data' / 'raw' / 'ds2_dense'
OUTPUT_BASE = PROJECT_ROOT / 'data'
IMAGES_ROOT = DATA_ROOT / 'images'

if not DATA_ROOT.exists():
    raise FileNotFoundError(f"Датасет не найден: {DATA_ROOT}")

pipeline = PreprocessingPipeline(
    data_root=str(DATA_ROOT),
    output_base=str(OUTPUT_BASE),
    images_root=str(IMAGES_ROOT)
)

print("Запуск пайплайна...")
pipeline.run()
print("Готово!")