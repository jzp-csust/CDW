import warnings, os
import argparse
warnings.filterwarnings('ignore')
from ultralytics import YOLO

class OptInit():
    def __init__(self):
        parser = argparse.ArgumentParser(description='PyTorch implementation of CDW')
        parser.add_argument('--lr0', default=0.001, type=float)
        parser.add_argument('--lrf', default=0.00001, type=float)
        parser.add_argument('--epochs', default=200, type=int)
        parser.add_argument('--patience', default=10, type=int)
        parser.add_argument('--batch', default=16, type=int)
        parser.add_argument('--imgsz', default=640, type=int)
        parser.add_argument('--workers', default=4, type=int)

        parser.add_argument('--optimizer', default='auto', type=str)
        parser.add_argument('--name', default='runs/train', type=str)
        parser.add_argument('--model', default='yolo11-ADown', type=str)
#'yolo11n' yolo11-ADown  yolo11-SRFD yolo11-goldyolo-asf yolo11-C3k2-iRMB yolo11-WFU yolo11-efficientViT yolo11-swintransformer yolo11-mobilenetv4
        parser.add_argument('--dataset', default='IndoorWaste', type=str) # IndoorWaste, cdw
        parser.add_argument('--multi_scale', default=False, type=bool, help="数据增强")
        parser.add_argument('--cos_lr', default=False, type=bool, help="学习率调整")
        parser.add_argument('--plots', default=False, type=bool, help="学习率调整")

        args = parser.parse_args()
        # args.time = datetime.datetime.now().strftime("%y_%m_%d_%H_%M_%S")
        # args.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.args = args
        self.parser = parser

    def initialize(self):
        # self.set_seed(self.args.seed)
        return self.args

if __name__ == '__main__':

    opt = OptInit()
    args =opt.initialize()

    model = YOLO(rf'ultralytics\cfg\models\11\{args.model}.yaml')
    # model.load('yolo11n.pt') # loading pretrain weights
    model.train(data=rf'dataset\{args.dataset}.yaml',
                cache=False,
                imgsz=args.imgsz,
                epochs=args.epochs,
                batch=args.batch,
                lr0 = args.lr0,
                lrf = args.lrf,
                close_mosaic=0,
                workers=args.workers, 
                optimizer=args.optimizer,
                patience=args.patience, 
                project=args.name,
                cos_lr = args.cos_lr,
                name=rf'{args.model}',
                device="0",
                exist_ok = False,
                )