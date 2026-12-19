# 训练获得模型参数，存储为model.pth
import torch
from data_pipe import AnimeDataset
from torch import nn
from torch.utils.data import DataLoader

from model import Model

if __name__ == "__main__":
    classifier = Model(24)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(classifier.parameters(), lr=3e-4)

    dataset_for_training = AnimeDataset("train")
    dataloader_for_training = DataLoader(
        dataset=dataset_for_training, batch_size=32, shuffle=True
    )
    # 共计十轮训练
    for round in range(10):
        idx = 1
        for img, label in dataloader_for_training:
            logits = classifier(img)
            loss = loss_fn(logits, label)
            classifier.zero_grad()
            loss.backward()
            optimizer.step()
            print(idx, "/", len(dataloader_for_training), "in round", round + 1, "/ 10")
            idx += 1
    torch.save(
        classifier.state_dict(),
        "C:/Users/25035/Desktop/onlyfans/university/AI/ai_final_project/anime_classify/model/model.pth",
    )
