from ultralytics import YOLO

model = YOLO('yolo11n-obb.pt')

model.train(
    data='data/yolo_obb_dataset/data.yaml',
    epochs=100,
    imgsz=640,
    batch=8,
    device=0,
    workers=4,
    pretrained=True,
    augment=True,
    project='runs/yolo_obb',
    name='dense_v1',
    exist_ok=True,
    patience=20,
    save_period=10,
    plots=True,
    degrees=5.0,
    translate=0.1,
    scale=0.5,
    fliplr=0.5,
)