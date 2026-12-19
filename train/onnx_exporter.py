# cpp客户端不能直接使用pth，该文件用于将pth转为onnx
import torch

from model import Model

if __name__ == "__main__":
    classifier = Model(24)
    # test_tensor仅用于跑通一次模型，用来记录计算过程，无实际意义
    test_tensor = torch.randn(1, 3, 224, 224)

    state = torch.load(
        "C:/Users/25035/Desktop/onlyfans/university/AI/ai_final_project/anime_classify/model/model.pth"
    )
    classifier.load_state_dict(state)
    classifier.eval()
    torch.onnx.export(
        classifier,
        test_tensor,
        "C:/Users/25035/Desktop/onlyfans/university/AI/ai_final_project/anime_classify/model/model.onnx",
        input_names=[""],
        output_names=[""],
        dynamo=False,
    )
    print("succeed")
