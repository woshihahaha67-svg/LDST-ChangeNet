import os
os.environ['CUDA_VISIBLE_DEVICES']='0'
import torch
print(torch.cuda.device_count())
print(torch.cuda.get_device_name(0))
from torch.utils.data import DataLoader, Dataset
import thop
import change_detection_pytorch as cdp
from change_detection_pytorch.datasets import LEVIR_CD_Dataset, SVCD_Dataset
from change_detection_pytorch.utils.lr_scheduler import GradualWarmupScheduler

from change_detection_pytorch.stanet.PAM2 import _PAMBlock  # 导入 PAM 解码器



DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

model = cdp.UnetPlusPlus(
    encoder_name="timm-efficientnet-b1",
    encoder_weights="imagenet",
    in_channels=3,
    classes=2,
    siam_encoder=True,
    fusion_form='diff',
).to(DEVICE)

print(model)
# # 替换为PAM解码器
# decoder = _PAMBlock(
#     in_channels=model.encoder.out_channels[5],  # 输入通道数
#     key_channels=64,  # 设置 key_channels
#     value_channels=64,  # 设置 value_channels
#     scale=1,  # 如果需要可以调整 scale
#     ds=1  # 下采样比例
# )
total = sum([param.nelement() for param in cdp.UnetPlusPlus().parameters()])
print("Number of parameter: %.2fM" % (total / 1e6))



train_dataset = LEVIR_CD_Dataset('E:/lsbianhua/train',
                                 sub_dir_1='A',
                                 sub_dir_2='B',
                                 img_suffix='.png',
                                 ann_dir='E:/lsbianhua/train/label',
                                 debug=False)

valid_dataset = LEVIR_CD_Dataset('E:/lsbianhua/val',
                                 sub_dir_1='A',
                                 sub_dir_2='B',
                                 img_suffix='.png',
                                 ann_dir='E:/lsbianhua/val/label',
                                 debug=False,
                                 test_mode=True)



train_loader = DataLoader(train_dataset, batch_size=2, shuffle=True,num_workers=0, drop_last=True)   #8
valid_loader = DataLoader(valid_dataset, batch_size=2, shuffle=True, num_workers=0)

loss = cdp.utils.losses.CrossEntropyLoss()
metrics = [
    cdp.utils.metrics.Fscore(activation='argmax2d'),
    cdp.utils.metrics.Precision(activation='argmax2d'),
    cdp.utils.metrics.Recall(activation='argmax2d'),
]

optimizer = torch.optim.Adam([
    dict(params=model.parameters(), lr=0.0001),
])

scheduler_steplr = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[50, ], gamma=0.1)

# create epoch runners
# it is a simple loop of iterating over dataloader`s samples
train_epoch = cdp.utils.train.TrainEpoch(
    model,
    loss=loss,
    metrics=metrics,
    optimizer=optimizer,
    device=DEVICE,
    verbose=True,
)

valid_epoch = cdp.utils.train.ValidEpoch(
    model,
    loss=loss,
    metrics=metrics,
    device=DEVICE,
    verbose=True,
)

# train model for 60 epochs

max_score = 0
MAX_EPOCH = 200

for i in range(MAX_EPOCH):

    print('\nEpoch: {}'.format(i))
    train_logs = train_epoch.run(train_loader)
    valid_logs = valid_epoch.run(valid_loader)
    scheduler_steplr.step()

    # do something (save model, change lr, etc.)
    if max_score < valid_logs['fscore']:
        max_score = valid_logs['fscore']
        print('max_score', max_score)
        torch.save(model, './best_model1225.pth')
        print('Model saved!')

# save results (change maps)
"""
Note: if you use sliding window inference, set: 
    from change_detection_pytorch.datasets.transforms.albu import (
        ChunkImage, ToTensorTest)
    
    test_transform = A.Compose([
        A.Normalize(),
        ChunkImage({window_size}}),
        ToTensorTest(),
    ], additional_targets={'image_2': 'image'})

"""
valid_epoch.infer_vis(valid_loader, save=True, slide=False, save_dir='./res')
