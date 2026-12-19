# 图像预处理，包括通道转换（read_image）,图像缩放与空白填充（letterbox）,张量化（to_tensor）
# read_image:读入训练数据，转化为三通道BGR
#            对四通道图像，将alpha与三通道叠加
# letterbox：图像等比例放缩至size*size可容纳最大部分，其余部分用灰色（114，114，114）填充
# to_tensor: 转为RGB，numpy.float32，CHW，根据ResNet18预处理方式归一化张量
import cv2
import numpy
import torch

# 背景色
BACKGROUND = (114, 114, 114)
# 预处理产生图像尺寸设定为224*224
SIZE = 224
# ResNet18归一化参数
# R, G, B
MEAN = numpy.array([0.485, 0.456, 0.406], dtype=numpy.float32)
STD = numpy.array([0.229, 0.224, 0.225], dtype=numpy.float32)


def read_image(path):
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    # 单通道灰度图（H,W）
    if len(img.shape) == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    # 四通道按alpha权重与背景色混合
    elif img.shape[2] == 4:
        bgr = img[:, :, :3].astype(numpy.float32)
        alpha = img[:, :, 3:4].astype(numpy.float32) / 255.0
        img = bgr * alpha + (1 - alpha) * BACKGROUND
        img = img.clip(0, 255).astype(numpy.uint8)
    return img


def letterbox(img):
    H, W = img.shape[0], img.shape[1]
    # 缩放比例N
    N = min(SIZE / H, SIZE / W)
    new_img = numpy.full((SIZE, SIZE, 3), BACKGROUND, numpy.uint8)
    if N <= 1:
        # 缩小时采用INTER_AREA
        resized_img = cv2.resize(img, (int(N * W), int(N * H)), cv2.INTER_AREA)
    else:
        # 放大时采用INTER_LINEAR
        resized_img = cv2.resize(img, (int(W * N), int(H * N)), cv2.INTER_LINEAR)
    # 居中后左上角坐标
    x, y = int((SIZE - N * H) / 2), int((SIZE - N * W) / 2)
    new_img[x : x + resized_img.shape[0], y : y + resized_img.shape[1]] = resized_img
    return new_img


# 将图像转化为可输入的张量
def to_tensor(img):
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(numpy.float32) / 255.0
    img = (img - MEAN) / STD
    return torch.from_numpy(img.transpose(2, 0, 1))


# 模块测试，
if __name__ == "__main__":
    img_test = read_image(
        "C:/Users/25035/Desktop/onlyfans/university/AI/ai_final_project/anime_classify/sample/sample.png"
    )
    out = letterbox(img_test)
    cv2.imwrite(
        "C:/Users/25035/Desktop/onlyfans/university/AI/ai_final_project/anime_classify/sample/test_for_pre.png",
        out,
    )
    print(to_tensor(out))
