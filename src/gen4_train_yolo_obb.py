from ultralytics import YOLO

model = YOLO('yolo11n-obb.pt')

model.train(
    data='data/yolo_obb_dataset/data.yaml',
    epochs=150,
    imgsz=640,
    batch=8,
    device=0,
    workers=4,
    pretrained=True,
    # Усиленные аугментации
    degrees=15.0,
    translate=0.2,
    scale=0.8,
    shear=5.0,
    perspective=0.0005,
    hsv_h=0.03,
    hsv_s=0.9,
    hsv_v=0.6,
    mosaic=1.0,
    mixup=0.2,
    copy_paste=0.3,
    erasing=0.4,
    auto_augment='randaugment',
    close_mosaic=15,
    cache=True,
    project='runs/yolo_obb',
    name='gen4',
    exist_ok=True,
    patience=30,
    save_period=10,
    plots=True,
    fliplr=0.5,
    flipud=0.0,
)