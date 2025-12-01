import warnings
warnings.filterwarnings('ignore')
from ultralytics import YOLO
import msvcrt
import time

if __name__ == '__main__':

    model_namel = 'yolo11-ADown'
    model = YOLO(rf'runs\train\{model_namel}\weights\best.pt') 
    model.val(data=rf'dataset\IndoorWaste.yaml', # IndoorWaste, cdw
              split='test', 
              imgsz=640,
              batch=16,
              # iou=0.7,
              # rect=False,
              # save_json=True, # if you need to cal coco metrice
              project='runs/val',
              name=rf'{model_namel}',
              )
    print("按任意键中断...")
    while True:
        if msvcrt.kbhit():  # 检测是否有按键按下
            key = msvcrt.getch()  # 获取按键
            print("\n用户中断操作！")
            break
        print(".", end="", flush=True)
        time.sleep(1)  # 模拟耗时操作