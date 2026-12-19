# 读取数据，依据8：2比例划分训练集和测试集
# 据此产生index.csv,并打上lable
import csv
import random
from pathlib import Path

# 设置随机种子，结果可复现
random.seed(67)
# 读取class列表储存在class_list
class_list = []
with open(
    "C:/Users/25035/Desktop/onlyfans/university/AI/ai_final_project/data/classes.txt"
) as f:
    for line in f:
        class_list.append(line.strip())


RAW = Path("C:/Users/25035/Desktop/onlyfans/university/AI/ai_final_project/data/raw")
header = ["file", "label", "split"]
content = []

for class_name in class_list:
    Data = Path(RAW / class_name)
    img_list = []
    for img in Data.iterdir():
        img_list.append([img.resolve(), class_name])
    random.shuffle(img_list)
    for i in range(round(len(img_list) * 0.8)):
        img_list[i].append("train")
    for i in range(round(len(img_list) * 0.8), len(img_list)):
        img_list[i].append("eval")
    for info in img_list:
        content.append(info)  # noqa: PERF402

# 写入index.csv
with open(
    "C:/Users/25035/Desktop/onlyfans/university/AI/ai_final_project/anime_classify/train/index.csv",
    "w",
    encoding="utf-8",
    newline="",
) as f:
    write = csv.writer(f)
    write.writerow(header)
    write.writerows(content)
