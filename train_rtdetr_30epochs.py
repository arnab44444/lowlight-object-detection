import os
import sys
from ultralytics import RTDETR

def main():
    print("=" * 60, flush=True)
    print("Resuming RT-DETR-L 30-Epoch Training from Epoch 1 Checkpoint...", flush=True)
    print("=" * 60, flush=True)
    
    last_pt = r'C:\Users\USWE\runs\detect\runs\train\rtdetr_l_30epochs\weights\last.pt'
    if os.path.exists(last_pt):
        print(f"Resuming from existing checkpoint: {last_pt}", flush=True)
        model = RTDETR(last_pt)
        results = model.train(resume=True)
    else:
        print("Starting fresh training...", flush=True)
        model = RTDETR('rtdetr-l.pt')
        results = model.train(
            data=r'E:\ml\lowlight object detection\data\processed\yolo_format\data.yaml',
            epochs=30,
            imgsz=640,
            batch=8,
            workers=0,
            cos_lr=True,
            close_mosaic=5,
            project=r'E:\ml\lowlight object detection\runs\train',
            name='rtdetr_l_30epochs',
            exist_ok=True,
            verbose=True
        )
    
    print("\nTraining completed successfully!", flush=True)

if __name__ == '__main__':
    main()
