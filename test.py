import os
os.environ['CUDA_VISIBLE_DEVICES']='1'
import cv2
import numpy as np

import torch
from torch.utils.data import DataLoader, Dataset
import albumentations as A

import change_detection_pytorch as cdp
from change_detection_pytorch.datasets import LEVIR_CD_Dataset, SVCD_Dataset
from change_detection_pytorch.utils.lr_scheduler import GradualWarmupScheduler

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

model = cdp.UnetPlusPlus(
    encoder_name="mobilenet_v2",  # choose encoder, e.g. mobilenet_v2 or efficientnet-b7
    encoder_weights="imagenet",  # use `imagenet` pre-trained weights for encoder initialization
    in_channels=3,  # model input channels (1 for gray-scale images, 3 for RGB, etc.)
    classes=2,  # model output channels (number of classes in your datasets)
    siam_encoder=True,  # whether to use a siamese encoder
    fusion_form='diff',  # the form of fusing features from two branches. e.g. concat, sum, diff, or abs_diff.
)

total = sum([param.nelement() for param in cdp.UnetPlusPlus().parameters()])
print("Number of parameter: %.2fM" % (total / 1e6))

model_path = 'D:/PycharmProjects/change/bianhua2/best_model1226FPN.pth'
model.to(DEVICE)
# model.load_state_dict(torch.load(model_path))
# model = torch.load(model_path)
model = torch.load(model_path, map_location=DEVICE)

model.eval()

test_transform = A.Compose([
    A.Normalize()])

path1 = 'E:/lsbianhua/test/A/test_115.png'
# path1 = 'E:/lsbianhua/train/A/train_44.png'
img1 = cv2.imread(path1)
img1 = test_transform(image=img1)
img1 = img1['image']
img1 = img1.transpose(2, 0, 1)
img1 = np.expand_dims(img1, 0)
img1 = torch.Tensor(img1)
img1 = img1

path2 = 'E:/lsbianhua/test/B/test_115.png'
img2 = cv2.imread(path2)
img2 = test_transform(image=img2)
img2 = img2['image']
img2 = img2.transpose(2, 0, 1)
img2 = np.expand_dims(img2, 0)
img2 = torch.Tensor(img2)
img2 = img2


pre = model(img1, img2)
pre = torch.argmax(pre, dim=1).cpu().data.numpy()
pre = pre[0]*255
cv2.imwrite('D:/PycharmProjects/change/bianhua2/result/FPN115.png', pre)



