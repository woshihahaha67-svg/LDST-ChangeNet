import cv2
import numpy as np

# 读取预测图和真实标签图
predicted = cv2.imread('D:/PycharmProjects/change/bianhua2/result/FPN115.png', cv2.IMREAD_GRAYSCALE)
ground_truth = cv2.imread('E:/lsbianhua/test/label/test_115.png', cv2.IMREAD_GRAYSCALE)

# 将灰度图转换为二值图（假设阈值为128）
_, predicted_binary = cv2.threshold(predicted, 128, 255, cv2.THRESH_BINARY)
_, ground_truth_binary = cv2.threshold(ground_truth, 128, 255, cv2.THRESH_BINARY)

# 创建一个彩色图像来显示结果
result = np.zeros((*predicted.shape, 3), dtype=np.uint8)

# 真阳性（白色）
result[(predicted_binary == 255) & (ground_truth_binary == 255)] = [255, 255, 255]

# 假阳性（红色）
result[(predicted_binary == 255) & (ground_truth_binary == 0)] = [0, 0, 255]

# 真阴性（黑色）
result[(predicted_binary == 0) & (ground_truth_binary == 0)] = [0, 0, 0]

# 假阴性（蓝色）
result[(predicted_binary == 0) & (ground_truth_binary == 255)] = [255, 0, 0]

# 显示结果
# cv2.imshow('Comparison', result)
# cv2.waitKey(0)
# cv2.destroyAllWindows()

# 保存结果
cv2.imwrite('D:/PycharmProjects/change/niubi/FPN115.png', result)
