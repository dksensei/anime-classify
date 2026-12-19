# 搭建数据管道，实现AnimeDataset类
import csv

import pre
from torch.utils.data import DataLoader, Dataset


class AnimeDataset(Dataset):
    def __init__(self, split):
        # self.list存储训练/测试数据
        self.list = []
        with open(
            "C:/Users/25035/Desktop/onlyfans/university/AI/ai_final_project/anime_classify/train/index.csv",
            "r",
            encoding="utf-8",
            newline="",
        ) as f:
            for row in csv.DictReader(f):
                if row["split"] != split:
                    continue
                file, label = row["file"], row["label"]
                self.list.append([file, label])
        # 读取classes.txt(手写)，建立类别与数字编号映射表
        self.table = {}
        with open(
            "C:/Users/25035/Desktop/onlyfans/university/AI/ai_final_project/anime_classify/train/classes.txt",
            "r",
            encoding="utf-8",
            newline="",
        ) as f:
            for idx, name in enumerate(f):
                self.table[name.strip()] = idx

    def __len__(self):
        return len(self.list)

    def __getitem__(self, index):
        img = pre.read_image(self.list[index][0])
        img = pre.letterbox(img)
        tensor = pre.to_tensor(img)
        label = self.list[index][1]
        return tensor, self.table[label]


# 模块测试
if __name__ == "__main__":
    dataset_test = AnimeDataset("eval")
    dataloader_test = DataLoader(dataset=dataset_test, batch_size=32, shuffle=True)
    for image, lable in dataloader_test:
        print(image.shape, lable.shape)
        break
