# 加载model.pth，获得正确率
# 经实验，一轮训练所得模型正确率为75/201，十轮为172/201
import torch
from data_pipe import AnimeDataset
from torch.utils.data import DataLoader

from model import Model

if __name__ == "__main__":
    classifier = Model(24)
    dataset_for_evaluating = AnimeDataset("eval")
    dataloader_for_evaluating = DataLoader(
        dataset=dataset_for_evaluating, batch_size=32, shuffle=True
    )

    # 加载模型
    state = torch.load(
        "C:/Users/25035/Desktop/onlyfans/university/AI/ai_final_project/anime_classify/model/model.pth"
    )
    classifier.load_state_dict(state)

    # 测试
    ac_num = 0
    total = 0
    classifier.eval()
    for img, label in dataloader_for_evaluating:
        logits = classifier(img)
        ac_num += (logits.argmax(dim=1) == label).sum().item()

    # 正确率
    print(ac_num, "/", len(dataset_for_evaluating))
