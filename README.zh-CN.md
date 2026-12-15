# 用 PyTorch 从零实现视觉语言模型

[English](README.md) · [项目主页](https://maisoeng.github.io/vision-language-model-from-scratch-in-pytorch/) · [模型代码](model.py) · [训练日志](docs/results/flickr8k/history.csv) · [训练权重](checkpoints/flickr8k.pt)

给定一张照片，模型能写出怎样的英文描述？这个项目用 **62 个步骤**实现了从图像分块到逐词生成的完整流程。视觉编码器、投影层和语言解码器共 **934,143 个参数**，全部从头训练，没有使用预训练权重。

## 先看模型写了什么

下图按 Flickr8k 测试清单的原始顺序展示前 6 张图片。左侧是模型实际接收的 48 × 48 输入，右侧依次为模型输出和 5 条人工描述中的第一条。生成时，模型只看到图像和起始标记。

![模型生成的句子与人工参考描述](docs/results/flickr8k/examples.png)

第一张图里，模型识别出了狗和雪地，却漏掉了另一只狗。第二张图里，它认出了泳池，却把游泳的狗描述成了跳水的男孩。

[查看全部 1,000 条预测](docs/results/flickr8k/predictions.csv) · [配置和完整指标](docs/results/flickr8k/metrics.json) · [实验记录](docs/results/flickr8k/README.md)

## 用自己的照片试试

建议在 Python 3.10 或以上版本的虚拟环境中运行。进入仓库根目录，将下面的路径替换为本地图片路径。

```bash
python -m pip install -r requirements.txt
python caption.py path/to/photo.jpg
```

仓库中已附带[最佳权重、词表和模型配置](checkpoints/flickr8k.pt)，CPU 即可推理，无需下载训练集。模型使用固定前缀 `<image> <bos>`，训练目标是生成简短的英文图片描述，尚未进行指令微调或视觉问答训练。

## 训练结果

使用 [Flickr8k](https://github.com/jbrownlee/Datasets/releases/tag/Flickr8k) 原始划分，训练集 6,000 张、验证集 1,000 张、测试集 1,000 张。每张图片有 5 条人工描述，每轮训练使用 30,000 对图文样本。

![训练与验证损失曲线](docs/results/flickr8k/loss.png)

12 轮中，训练损失从 4.325 降至 2.274。验证损失在第 **6** 轮达到最低值 **2.873**，到第 12 轮回升至 2.906，出现过拟合迹象。下表使用第 6 轮的权重在测试集上评估。

| 测试条件 | 损失 ↓ | BLEU-1 ↑ | BLEU-2 ↑ | BLEU-3 ↑ | BLEU-4 ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| 原图与参考描述配对 | 2.842 | 47.08 | 26.68 | 13.83 | 7.64 |
| 换成清单中的下一张图 | 3.000 | 42.36 | 21.40 | 10.03 | 5.47 |

**模型是否真的在看图？** 保留参考句子，将图片循环错开一位，最后一条对应第一张图。错配时，每个词的平均损失增加了 0.159 nat，说明正确图片能帮助模型预测下一个词。 在 1,000 张测试图上，模型生成了 **179 种不同的句子**。它常常复用相似句式，也会认错物体、动作和颜色。

- **损失**衡量给出图片和正确上文后预测下一个词的难度。按有效目标词计算平均交叉熵，单位为 nat，忽略图像、起始和填充位置。
- **BLEU** 衡量模型独立生成的句子与 5 条参考描述之间的词组重合度。采用语料级计分，范围为 0–100。分值不能直接当作描述正确率。

## 复现实验

```bash
python train.py --device cpu --threads 6
python caption.py path/to/photo.jpg --checkpoint runs/flickr8k/best.pt
```

首次运行会下载约 1.1 GB 数据到 `data/`。也可以预先将 `Flickr8k_text.zip` 和 `Flickr8k_Dataset.zip` 放在该目录。新训练产生的曲线、指标、预测和最佳权重保存在 `runs/flickr8k/`，仓库中展示的结果另存于 [docs/results/flickr8k](docs/results/flickr8k/)。

| 用途 | 命令 |
| --- | --- |
| 随机单图示例，训练 5 步 | `python scaffold.py` |
| 离线运行单元测试 | `python -m unittest discover -s tests -v` |
| 加载仓库中的最佳权重，在完整测试集上重新计算指标 | `python evaluate.py` |
| 取 120 张训练图和各 20 张验证、测试图跑两轮，仍需数据集 | `python train.py --limit 120 --epochs 2 --out runs/small` |
| 自动选择可用的 CUDA 或 CPU | `python train.py` |
| 用已有记录和数据集重新绘图 | `python report.py --out docs/results/flickr8k` |

## 从图像到文字

| [model.py](model.py) 中的步骤 | 在本次实验中的作用 |
| --- | --- |
| 01–06 | 将图像切成 16 个 12 × 12 的图块，加入分类标记和位置向量。 |
| 07–19 | 用矩阵运算实现查询、键、值、缩放点积和多头注意力。 |
| 20–29 | 用 GELU、层归一化和残差连接搭建视觉 Transformer。 |
| 30–33 | 去掉分类标记，将每个图块的 64 维特征映射到 128 维语言空间。 |
| 34–41 | 构建词表，加入文本位置向量，用图像特征替换图像占位符。 |
| 42–48 | 通过因果掩码和两层解码器，预测下一个词的分数。 |
| 49–56 | 对齐标签，计算掩码损失，实现贪心解码和 top-k 采样。 |
| 57–62 | 初始化参数，用自动微分和基础 SGD 完成单样本训练。 |

[单图示例](scaffold.py) 保留了原始教学循环。[正式训练脚本](train.py) 复用原模型，加入小批量计算、AdamW 优化和验证集选模。[测试](tests/) 检查了单张与批量输出的一致性、梯度、因果掩码及评估逻辑。

项目由 [MaiSoeng](https://github.com/MaiSoeng) 在 [Deep-ML](https://deep-ml.com) 上逐步实现。图片缩略图和参考句子来自 Hodosh、Young 与 Hockenmaier 的 [Flickr8k 研究](https://doi.org/10.1613/jair.3994)，原始压缩包不随仓库分发。
