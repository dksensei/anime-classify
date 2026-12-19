# Anime Classifier食用指南

## 一、功能概述

本项目为一小型图像分类项目源码及模型权重，可识别对象如下，共24类：
<details>
<summary>展开</summary>

1. 动漫人物：
   1. 千早爱音
   2. 迪奥
   3. 波奇
   4. 范马勇次郎
   5. 初音未来
   6. 伊地知虹夏
   7. 重音
   8. 喜多郁代
   9. 鲁路修
   10. 御坂美琴
   11. 阿尔托莉雅
   12. 白井黑子
   13. 明日香
   14. 远坂凛
   15. 友利奈绪
   16. 夜神月
   17. 山田凉

2. 网络迷因：
    1. 奶蛙
    2. 奶鼠
    3. 奶蛋
    4. 奶狗
    5. 奶粉
    6. 豆奶
    7. 凑企鹅

</details><br>
项目收集了共1006张图像数据，每个类别下按8：2划分训练集与测试集，共计805张作为训练集，201张做为测试集。<br>
经测试，最终模型在测试集达到了85.57%正确率

## 二、项目结构

本项目采用python进行训练得到参数，再用cpp加载参数用于分类

``` ?
anime_classify/
├── client/
│   └── main.cpp            #cpp客户端源码
├── model/
│   ├── model.pth           #用于py的模型参数
│   └── model.onnx          #用于cpp的模型参数
├── sample/
│   └── sample.png          #测试图（构成主义奶龙）
├── train/
│   ├── classes.txt         #类别清单
│   ├── index.csv           #数据集划分清单
│   ├── pre.py              #py图像预处理函数
│   ├── data_pipe.py        #py数据管道
│   ├── model.py            #py网络构建
│   ├── split.py            #划分数据集
│   ├── train.py            #py训练代码
│   ├── eval.py             #py评估代码
│   └── onnx_exporter.py    #产出cpp模型
├── CMakeLists.txt          #cmake构建脚本
└── README.md               #本文件
```

## 三、如何使用

执行 `anime_client.exe`，输入待判断图片路径（或直接将图像拖入窗口），回车即可。<br>
程序会输出最有可能是图像中人物/生物的中文名称，之后是该类别的`logit`。也就是说，第一行就是模型判断该图片所属类别。<br>
具体见`四、环境要求`

## 四、环境要求

### 1、直接运行发布版

- 操作系统：Windows 10 / 11 64 位
- 解压 `Release.zip` 后，`anime_client.exe`、`opencv_world4120.dll`、`model.onnx` 必须放在同一目录
  
### 2、从源码编译 cpp 客户端

| 项目 | 要求 |
| --- | --- |
| 操作系统 | Windows x64 |
| 编译器 | Visual Studio 2026 Build Tools（MSVC 14.51，工具集 v145） |
| CMake | 3.20 及以上（实测 4.4.2） |
| OpenCV | 4.12.0 预编译版（x64 / vc16），需包含 `core`、`imgproc`、`imgcodecs`、`dnn` 模块 |

### 3、Python 训练、评估与导出 ONNX

仅重新训练、评估或重新导出模型时需要。

| 组件 | 版本 |
| --- | --- |
| Python | 3.14.7 |
| NumPy | 2.5.5 |
| opencv-python | 4.14.0.94 |
| PyTorch | 2.14.1+cpu |
| torchvision | 0.29.1+cpu |
| ONNX | 1.23.2 |
| onnxruntime | 1.32.0 |
| onnxscript | 0.7.2 |

## 五、如何复现训练、评估、编译客户端

**重要提醒**：**源码中几乎所有路径都采用本机绝对路径（因为好写），若想从头构建，须将所有路径更改为所在机器路径**
自带模型参数训练数据不公开。
以下 PowerShell 命令均在项目根目录执行。第一次复现前，请先修改脚本内的绝对路径，涉及：

```text
train\split.py          data 数据集、classes.txt、输出 index.csv 的路径
train\data_pipe.py      index.csv、classes.txt 的读取路径
train\train.py          保存 model.pth 的路径
train\eval.py           加载 model.pth 的路径
train\onnx_exporter.py  加载 model.pth、输出 model.onnx 的路径
client\main.cpp         readNetFromONNX 中 model.onnx 的路径
```

其中数据集结构为`类别名/数据`，未作错误处理，需保证不含其它类型文件

### 1. 准备 Python 环境（已有可用虚拟环境可跳过）

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install torch==2.14.1+cpu torchvision==0.29.1+cpu --index-url https://download.pytorch.org/whl/cpu
pip install numpy==2.5.5 opencv-python==4.14.0.94 onnx==1.23.2 onnxruntime==1.32.0 onnxscript==0.7.2
```

训练使用 ImageNet 预训练 ResNet18。第一次运行时会自动下载约 45 MB 的权重并缓存；之后不再重复下载。整个训练与评估过程使用 CPU 即可。

### 2. 划分数据集，生成 `train\index.csv`

```powershell
.\.venv\Scripts\python.exe train\split.py
```

- 读取 `classes.txt` 中的 24 个类别，以及 `data\raw\<类别名>\` 下的图片；
- 固定随机种子 67，每个类别按 8:2 分成 `train` / `eval`；
- 输出 `train\index.csv`，列名为 `file,label,split`；
- 正确结果为：**train 805 条，eval 201 条，共 1006 条**。

仓库中已经带有现成的 `train\index.csv`；如果数据位置没有变化，可以跳过这一步（重新运行会按同一种子生成相同划分）。

### 3. 训练模型，得到 `model\model.pth`

```powershell
.\.venv\Scripts\python.exe train\train.py
```

- 网络：ResNet18，输出层改为 24 类；
- 输入：`[B, 3, 224, 224]`，预处理为 RGB + ImageNet mean/std 归一化；
- 损失函数：`CrossEntropyLoss`；
- 优化器：Adam，学习率 `3e-4`，batch size 32；
- 训练 10 个 epoch，逐 batch 打印进度；
- 结束后保存 `model\model.pth`（约 44.8 MB）。

### 4. 在测试集（eval）上评估

```powershell
.\.venv\Scripts\python.exe train\eval.py
```

脚本会加载 `model\model.pth`，在 201 张 eval 图片上统计正确数量并打印，例如：

```text
172 / 201
```

约 85.57% 的准确率（随机猜测 24 类约 4.2%）。

### 5. 导出 C++ 可用的 ONNX 模型

```powershell
.\.venv\Scripts\python.exe train\onnx_exporter.py
```

- 读取 `model\model.pth`，创建 `Model(24)` 并加载权重；
- 用固定的虚拟输入 `[1, 3, 224, 224]` 导出 `model\model.onnx`（约 44.7 MB）；
- 使用 `dynamo=False` 的稳定导出方式；如果 OpenCV 读取失败，可再显式指定 `opset_version=13`；
- 打印 `succeed` 即完成。

### 6. 编译 C++ 客户端

确认 `CMakeLists.txt` 中的 `OpenCV_DIR` 指向本机 OpenCV 4.12 的 `build` 目录（默认 `D:/dev/opencv/build`）。在项目根目录执行：

```powershell
cmake -S . -B build -A x64
cmake --build build --config Release
```

- 必须带 `--config Release`；Debug 版依赖 `opencv_world4120d.dll` 和调试版 VC++ 运行库，不能直接发布；
- 成功后产物在 `build\bin\Release\`：

```text
anime_client.exe
opencv_world4120.dll
```

- CMake 的后处理会自动把 `opencv_world4120.dll` 复制到 exe 同目录。

### 7. 运行客户端

见`三、如何使用`。

## 六、特别鸣谢

### 特别鸣谢`艾岛观子`，为我贡献了奶家人数据集中的相当一部分

<p align="center">
  <img src="data:image/jpeg;base64,/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDABIMDRANCxIQDhAUExIVGywdGxgYGzYnKSAsQDlEQz85Pj1HUGZXR0thTT0+WXlaYWltcnNyRVV9hnxvhWZwcm7/2wBDARMUFBsXGzQdHTRuST5Jbm5ubm5ubm5ubm5ubm5ubm5ubm5ubm5ubm5ubm5ubm5ubm5ubm5ubm5ubm5ubm5ubm7/wAARCACgAKADASIAAhEBAxEB/8QAGwAAAgMBAQEAAAAAAAAAAAAAAwQBAgUGAAf/xAA3EAACAgEDAgMGBAQGAwAAAAABAgADEQQSIQUxE0FRFCIyYXGBUlORkiMzQqEGFSRicrFD0fH/xAAaAQADAQEBAQAAAAAAAAAAAAAAAQIDBAUG/8QALBEAAgIBAgUCBAcAAAAAAAAAAAECEQMSIQQTFDFRIkFCUnHwBRUyYYGh0f/aAAwDAQACEQMRAD8AGBLBZYDmXCyxFVWW2y6jnjvLlSByCPqIACCz22EngsAKAT22ExIxiAFMcycS2MycQAriexkwipntGqagvPn6zDLnjj+pcYOQumlsf0A+cMugB+Jz9hG1EuBOCXGTfY2WNISPThjhz9xAW6C1ORhh8prSYR4ua7ieNHPlSDgjBkYzNrUaVLhyMN5ETKtqalyr/wD2d+LPHJ9TKUHEXZYJxGGEC44m5AYCTomNmptJ5ROB9Z53FdbOf6RmW0KeF0/cfifkwAc6WPF14OBgc9o91r+QgAHJgOg1/wASx/QYhesnisfeIDH28z20+ohMT2IwKgGP9S0o0+nqsr7EYb6xMCbVi+1dI9SFz9xEBg+ISOwk1tuB9RLVVgq0pWMN98ScktMW0VFW6GahGKrKycB1J9MzP1Gqp0lDX6knw1OAo/qMW0fW9Nr7RT4RrZvhyQQf/RnmcmU1qZo8unZI6JcSwiuksLVkE5KnGYyDOKSp0bRepWSZGZ7MgnmJMoHZqlRtoBZh3A8oDUbdTWQAQ45APeZPU+ovodG1tYBtZ9oJ8ifOI9F65fqNWNPqmDlslHxgg+k9LFiaWtHI8jb/AGNIiCcRnUDFpI7NzF2noRdqyXsU1pJpWsd7GCzQuAr06IPIRBh4nUdPX5KCxj2qOXAlCNboibdIzepgOsn/AFCj0WP9MTboqx6zP6od2sb5cRe4CJngJYrzPBYwK+c1ek35/wBOw4IOJlkcw+is8PV1N/uxEwBlfD1N1foTBVjLuv3Ea6knh9Uc/iAMVVtmpU+R4mU91RUe5kdeos1GkVKxlq33bfUTL6Porjra7nRkrqO4lhjJ9J1llCWMQ4OQcAgy9OjpRg2CxHbcZxdRoi4lcmT7B9EhFW5uCxzj5RsDiDVoRTmefJuTs6Yx0qicSrdoTHEo+BEkMw+s9P8AHrcYJrfk7e6n1mT0npPs+sFhfxGHwgDGPmZ1TtzBM068eeUY6TF4E3aF9WuAuPLiJmO6jmv6RNp6PDu8aM8iqROkG7qlr+SqBGLDuuMFo8A2N5kxitQTkzoMzoNA4OnQD+kczI1bb9S5+cNTqWqUqvnF2yzEnziAGRJEsRPARgDYcyudpB9OYRhBmSxjvVyGu01n4lmZqDtIb0Me6gG8DSs2OBgRHVDhv1mLZaQVn/iEjzAMIjxRGJ2n/bCKx855uZetnVDsNFiR7rlD9MypbWj4LdO3/IMIIPLb5ktiqJ3dRbvbpV+m4yRXaebtW7fKtQo/XvK757fHqYaQhIAwowPrmUzkyMzwiGQ4yh+kUePgZGPWI2DaxB8p6fCS9LRyZlvZ7Q1PazAMqjd5zTq0NnlYk47rd2p02sPh2uqHkYMW0XULzbtsvsOe2WnQ2zNUfQfYbM/zK/1g7NPZWOWT9ZxTaq9bgPGs2n/cY3uZ8Ztsz/yMnUytKOhsZl/B+sE2p299v6zIr0Rt7Wv+6ML0fd3dz95PNoNA6dYnmy/rJqvqsbG9f1ih6EgGST+sJpOiUmzLA8fOJ5bHoNXVUq1VeLkOB23dotcFdSAMnHkYDUdJ04szg/qYvqdFXTp3sUEbRnOTIeTeilELUvvBT5CF2zO/w8tllD2WMTngZmvsnDnfrN4dgIXEnBhtk9smNl2BwZYKYXZJCQsLBhZYLLhJYLCxWUAgNZVx4i/eN7eZ4qCMEcGb4cjhKzOcdSOe6/o/aNF4iD36+ftOUBKsCO4n0BQCOexnMdd6SdLYb6EzS3fH9JnrtHIK1Xi0KT8QmkmHUEGc+pKtkR6m9lxh/tM2ikzoNCxWwAzo9PUConJ6DUM5GSMzqdDZuqGWzMJI0TGm04xzAECs+4pJjBcQT2hRkkSaCxSxbLH97gTM605atdJV8T/FjyE0NXqwtbGvl8ZA9Yn07TOf4+oGbGOcmZyahuy1uMaLTDTaZKwOw5+sYCy4WWCzglJt2alNs9thQhPlLCs+kFGT7ILQHbPbYbwjPGv5R6J+A1IEFk4l9uJGMQ7BZTEqe8uYKxsRpiFF4hSFdSrDIPcGCWXE+gOEwup/4fPL6NVKnkp5/aYh0hWzaxww8j3ndqfWC1Oh0+qX+LWCfxDgj7yGh2ccq+CQDaw+gmxouqLpEGbXb5Yi/VKE0Nqru3KeRnvDW6yjwkRUXe5AGGz/AGxJpMq2h/8Azy61M1qqr6sZVdXbqG93Ln17LK+x1VDNv8Rh69h9obSnfYcDAHkJxzzpfpRtHG/cPptKd2+5t7/2E0EWDqXOI0iYnIozzOzRtRIWswiqBJEsBOzHw8ImTm2eAkz3aem9Ig9PT0iMZBAlGUeUsTIMiWOMu6Gm0AYYi9/wk+kbbmL2rxOLJgcN12NYzsUUQgEzPEb8R/WR4zj+tv1no85eDb8vl8xrASe8xzc/42/We8az8bfrJlmtUhr8PfzDXXNGt3TrCUBZRkMRyIHrGjpp0nSTTWqFiMkDviCa52GGdiD5E95DWMwUMSwX4QTnH09JjjbgmmXLgW3dk6u/GeY30usikMRy3MRJDdwDLC1wOGYfQzF4rVGvSvydHUMCHAnLe0W/mv8AuM97Td+bZ+4zeLUVSMnwMn8R1YHyk/Yzk/abvzrP3GR7Td+dZ+8ytYugl5OunvtOS9pu/Os/eZ72m786z95j1h0EvJ1v2kGcl7Td+dZ+8z3tN351n7jDWHQS8nVGQTOao1t9VqsLXPPIJyDOjYylKznzYHhatlWMC8IxgnMbVmBgZml0/RbzU9uk1TgsCGTGzHzzMuavShpGuRCLbbdjMd3wqQM8L/VMoLc9riG1DYZt6WhtuuGk1JCu2KzjFh5xjHZfnMvS0XjWGsaZbHTO+uwcAfP0+sbZl1WoCirVai607Q92UVc/IeQmdUNmsVXO4LYA2OcgHn6ypVZji16Wm/b79zW09OnrR/G06DTs5L2s52hR2CHu0W6hRUmkD16TZl+Lq3LIV8ufUx1nvcXOVprUsV0q2VIu7n5jtiI9WFq06YXVeHYVbxAqbVJzx24PEqVUZYnJ5Fv/AGW0tQ9gpavRJqrbHcHcCSAMeh+cYv01tYq2dHqsLoGbFbe6fTvFTRdZotDp6QfFcvZxxhSQAT6DiWsZtT1ahNPveqtkqDLnBAxk/wDcXsU7cm78+f8AQelqW/V2+JpqVwQPDa3wwp/7P0mg+hzqdVWlekrrWp1rCuN3lgnJz9/KZxehuqahrabLs3EqEbAHvefH0mi+P80ttuSjT6ZbHRrD8VmRg/Xv9BHGicrlf8ffuZnUKFr8KzZUmRh1qtDDI8xjtxNNdPV4dSroFLNQRt8cbgTyBg85+feZ/U6rayLDWKkpfwaqyOcAZz8/X7zSq1Feq1NLh6rHNlbe5Xhlwp35OPWJJWwySk4Rf18gLdFpQldN4upsrpa9tgB4Jzgk85HaJ9M02+y3Usm+nTKXIYfEfIRsJa3SGRhnWMhwhPvmktk8fX+0T6ba5r1VW47Bp7GC54zgcwdWi4OXLluMnT6XwV01osa+tWutNO3jIzjJ9B5RLW06epKG0z2N4ilir4yvOB2jtexbHoqwyUaSxWdRwzEZbn+0S1rV3Vae9SosZdlij8S8Zx8xiKVUVhcta32FVPvD6zqmPJnKr8Q+s6dm5ixkcf8ACQxgXMszQTtNDzTEkpY9bh62ZGHYqcERoV1+aCWFNX5axclnpdfjfdMC3UdaVIOqvIPf3zA0326ezfS7VvjG5TzH/Bpx/LWJXFFJwoEjInDdhDi8TtKJS217mL2uzse5Y5Mnx7fB8LxH8LOdmeM/SZuu1Toh8Nip+U0NV7vSKLU4sJXcw7nMIwclY3xmNbUW9ouwR4r4K7D73dfT6SatVqKEZabrK1buFYjMPpkrspRigJIjC6eg961iph1eP5TOpvt0776LHrYjGVODiUZizFmJJPJJmwul05/8KS40em/JSPQx9Zju6May+21VW2x3CDChjnaPlLVaq+lGSq2xFb4grYBmwNFpfyEk+x6X8hIaWLrMVVpMTx7fH8bxH8XOd+ec/WeS103lGILgq3zB7zb9j0v5CT3sel/ISGhh1mPwYi621KzplvZUfk1huD9pTOM89pr39J0VzBjVtYY5Q4zLN0/Skt/CHP8AaPQJcbFXsY6HdYqjliRgTpGbufKKV6TT02B66wrAYzLvtbuPLGY4xo5uIz81ql2Ja1T/AFLz25gjYGHukH6Sj1ITnn9YNVFYIBOO/Mo5j//Z" alt="老资历我敬你" width="160">
</p>
