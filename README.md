# MiniVLM

MiniVLM是一个极简的学习VLM的项目，视觉backbone用 SigLIP，LLM使用的是Qwen2.5-0.5B-Instruct。通过两阶段训练让LLM具备多模态能力。
Stage1（特征对齐）：通过训练两层 MLP（Projector）把视觉特征映射到 Qwen2.5 的词向量空间，支持英文图片描述、围绕一张图片的多轮问答和纯文本对话。
Stage 2（指令微调）：通过训练Projector和微调LLM让模型可以具备连续的图文问答能力。

本地已有两阶段训练权重。**只想试用模型，可以直接运行 `test_sft.py`，无需准备训练集或重新训练。**

![数据流](asset/data_flow.png)
## 环境安装

```powershell
conda create -n mini-vlm python=3.10 -y
conda activate mini-vlm
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install transformers==4.57.6 peft==0.17.1 accelerate==1.13.0 Pillow==10.4.0 tqdm==4.67.1
```

项目只保存了 Projector 和 LoRA 等训练产物，不包含基础模型。首次运行时，若本地没有缓存，还需联网下载 `google/siglip-base-patch16-224` 和 `Qwen/Qwen2.5-0.5B-Instruct`。缓存完整后，可在 PowerShell 中设置 `$env:HF_HUB_OFFLINE = "1"` 离线运行。


## 快速开始

示例图片可替换为自己的 JPG 或 PNG 文件。

```powershell
conda activate mini-vlm
python test_sft.py --image "D:\dataset\coco2014\coco-val2014\COCO_val2014_000000000042.jpg" --max-new-tokens 1024
```

看到 `你🙋：` 后，输入 `Describe this image in one sentence.`，再输入 `What else can you see?` 继续追问。省略 `--image` 会从纯文本会话开始。默认优先使用 CUDA，也可指定 `--device cpu`。

| 会话命令 | 效果 |
| --- | --- |
| `/image D:\images\cat.jpg` | 加载新图片并清空对话历史 |
| `/reset` | 清空历史，保留当前图片 |
| `/text` | 移除图片，开始新的纯文本会话 |
| `/exit` | 退出程序 |

`test_sft.py` 默认加载 `sft/projector.pt` 和 `sft/lora/`。要测试中间版本，可添加 `--sft-dir sft/checkpoint-5000`。请使用同一目录下配套的 Projector 和 LoRA。

### 
## 两阶段训练


### 1. 准备数据

两个脚本的默认数据目录如下。若使用其他目录，分别通过 `--data-root` 指向包含对应 JSON 文件的文件夹。

```text
D:\dataset\
├── coco2014\
│   ├── captions_val2014.json
│   └── coco-val2014\              # 文件名对应 images[].file_name
└── coco2017\
    ├── llava_instruct_80k.json
    └── train2017\                 # 文件名对应每条样本的 image 字段
```

- **阶段一：COCO 2014 图像描述。** 按图片 ID 升序留出前 500 张，其余图片的每条英文描述各构成一个训练样本。同一张图片的描述不会跨集合。
- **阶段二：LLaVA-Instruct-80K。** JSON 顶层是样本列表，每条包含 `image` 和 `conversations`。对话轮次用 `from` 标记 `human` 或 `gpt`，用 `value` 存放文本。脚本移除 `<image>` 占位符，在整段对话前只拼接一次图像特征。

### 2. 训练 Projector

冻结 SigLIP 和 Qwen，只训练 Projector。默认训练 1 轮，批大小为 8，梯度累积 4 步，学习率为 `1e-4`。

```powershell
python train_feat_proj.py --data-root "D:\dataset\coco2014"
python test_feat_proj.py
```

`test_feat_proj.py` 启动后，在 `input image path:` 提示处输入不带引号的图片路径，即可生成英文描述。**直接回车则进入单次纯文本提问**，按 `Ctrl+C` 退出。

### 3. 联合微调 LoRA 和 Projector

保持 SigLIP 冻结，训练完整 Projector 和 Qwen 注意力层的 LoRA（`q_proj`、`k_proj`、`v_proj`、`o_proj`，秩为 16，`alpha=32`）。默认训练 1 轮，批大小为 4，梯度累积 4 步。LoRA 和 Projector 的学习率分别为 `1e-4`、`2e-5`。

```powershell
python train_sft.py --data-root "D:\dataset\coco2017"
python test_sft.py
```

### 4. 断点续训

阶段二每 1,000 次优化器更新保存一次 `checkpoint-<步数>/`。该目录除了 `projector.pt` 和 `lora/`，还包含恢复优化器和训练进度所需的 `training_state.pt`。输出根目录仅保存推理权重，不能直接作为 `--resume` 的输入。

例如，从本地已有的第 5,000 步继续训练到第 5,100 步，并把结果保存到新目录：

```powershell
python train_sft.py --resume sft/checkpoint-5000 --output-dir ./resumed --batch-size 4 --grad-accum 4 --max-steps 5100
```

续训时保持数据集、批大小和梯度累积步数不变。`--max-steps` 是全局更新步数上限，不是追加步数。上例不会到达下一个千步保存点，因此 `./resumed/` 中的结果可用于推理，但不包含第 5,100 步的训练状态。

## 模型实现

`224 × 224` 的 RGB 图片经 SigLIP 编码后得到 196 个 768 维特征。Projector 通过 `Linear(768, 896) → GELU → Linear(896, 896)` 将它们转换为 196 个视觉 token，再与文本嵌入沿序列维拼接。若文本长度为 `L`，Qwen 接收的张量形状为 `[B, 196 + L, 896]`。

图像和提示词作为上下文参与注意力计算，但不作为预测目标。训练时，模型将隐藏状态与下一位置的标签对齐，只对标签不为 `-100` 的位置调用 `lm_head` 并计算交叉熵，即只监督回答和结束符。

| 文件 | 作用 |
| --- | --- |
| [mini_vlm.py](mini_vlm/mini_vlm.py) | 模型结构、损失计算、生成与手写贪心解码 |
| [dataset.py](mini_vlm/dataset.py) | 共享图像预处理、COCO 划分与批处理 |
| [train_feat_proj.py](mini_vlm/train_feat_proj.py) / [test.py](mini_vlm/test.py) | 阶段一训练与交互式图片描述 |
| [train_sft.py](mini_vlm/train_sft.py) / [test_sft.py](mini_vlm/test_sft.py) | 阶段二对话数据处理、微调、续训与多轮推理 |
