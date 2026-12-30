"""COCO 2014 图像描述数据，以及训练和推理共用的预处理。"""

import json
from pathlib import Path

import torch
from PIL import Image
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset
from transformers import SiglipImageProcessor


DEFAULT_ROOT = Path(r"D:\dataset\coco2014")
DEFAULT_CHECKPOINT = Path(__file__).with_name("projector.pt")
TEST_IMAGES = 500
# 与 MiniVLM 的 SigLIP base-patch16-224 对应：224×224，RGB 均值和标准差均为 0.5。
image_processor = SiglipImageProcessor()


def load_coco(root: Path, *, test: bool):
    """按图片 ID 排序，前 500 张留作测试；同一张图的所有描述属于同一个集合。"""
    with (root / "captions_val2014.json").open(encoding="utf-8") as f:
        coco = json.load(f)
    paths = {img["id"]: root / "coco-val2014" / img["file_name"] for img in coco["images"]}
    ids = sorted(paths)
    split_ids = ids[:TEST_IMAGES] if test else ids[TEST_IMAGES:]
    captions = {image_id: [] for image_id in split_ids}
    for ann in coco["annotations"]:
        if ann["image_id"] in captions:
            captions[ann["image_id"]].append(ann["caption"].strip())
    return [(paths[i], captions[i]) for i in split_ids]


def load_image(path: Path) -> torch.Tensor:
    with Image.open(path) as image:
        return image_processor(images=image.convert("RGB"), return_tensors="pt").pixel_values[0]


def caption_prompt(tokenizer) -> list[int]:
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": "Describe this image in one sentence."}],
        add_generation_prompt=True,
    )

class CocoCaptions(Dataset):
    def __init__(self, root: Path, tokenizer):
        self.samples = [
            (path, caption)
            for path, captions in load_coco(root, test=False)
            for caption in captions
        ]
        self.tokenizer = tokenizer
        self.prompt_ids = caption_prompt(tokenizer)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, caption = self.samples[index]
        answer = self.tokenizer.encode(caption, add_special_tokens=False)
        ids = self.prompt_ids + answer + [self.tokenizer.eos_token_id]
        return load_image(path), torch.tensor(ids)

    def collate_fn(self, batch):
        images, sequences = zip(*batch)
        pad_id = self.tokenizer.pad_token_id
        # 用 pad_id 在较短序列的右侧补齐到当前批次的最大长度 L_max。输出形状为 [B, L_max]。
        input_ids = pad_sequence(sequences, batch_first=True, padding_value=pad_id)
        attention_mask = input_ids.ne(pad_id)
        # 仅监督描述和 EOS；图像 token 的标签由 MiniVLM.forward 补齐。
        labels = input_ids.masked_fill(~attention_mask, -100)
        labels[:, :len(self.prompt_ids)] = -100
        return {
            "pixel_values": torch.stack(images),
            "input_ids": input_ids,
            "attention_mask": attention_mask.long(),
            "labels": labels, #[-100 -100 ...  answerids ...-100, -100..........]
            #input_ids:     [prompt_ids, answer_ids, pad_id, pad_id...]
            #attention_mask:[True, True,..........., False, False.....]
            #labels:        [-100 -100 , answer_ids, -100, -100, .....]
        }



class LlavaInstruct(Dataset):
    def __init__(self, root: Path, tokenizer):
        with (root / "llava_instruct_80k.json").open(encoding="utf-8") as f:
            self.samples = json.load(f)
        self.image_dir = root / "train2017"
        self.tokenizer = tokenizer
        self.assistant_header = tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        # 遇到坏样本就顺延，最多遍历一圈，避免无限递归。
        for offset in range(len(self)):
            idx = (index + offset) % len(self)
            sample = self.samples[idx]
            try:
                return self._load_sample(sample)
            except (KeyError, OSError) as exc:
                print(f"Skipping index={idx}, image={sample.get('image')}: {exc!r}", flush=True)
        raise RuntimeError("No readable samples in the dataset")

    def _load_sample(self, sample):
        # MiniVLM 在整段对话前拼接一次图像特征，不再需要文本占位符。
        roles = {"human": "user", "gpt": "assistant"}
        messages = [
            {"role": roles[turn["from"]], "content": turn["value"].replace("<image>", "").strip()}
            for turn in sample["conversations"]
        ]
        ids = self.tokenizer.apply_chat_template(messages, add_generation_prompt=False)
        # Qwen 模板中每轮只监督 assistant 正文和 <|im_end|>，不监督角色头和换行。
        labels = [-100] * len(ids)
        header = self.assistant_header
        for i, token in enumerate(ids):
            if token == header[0] and ids[i:i + len(header)] == header:
                start = i + len(header)
                end = ids.index(self.tokenizer.eos_token_id, start) + 1
                labels[start:end] = ids[start:end]
        image = load_image(self.image_dir / sample["image"])
        return image, torch.tensor(ids), torch.tensor(labels)

    def collate_fn(self, batch):
        images, sequences, labels = zip(*batch)
        pad_id = self.tokenizer.pad_token_id
        input_ids = pad_sequence(sequences, batch_first=True, padding_value=pad_id)
        return {
            "pixel_values": torch.stack(images),
            "input_ids": input_ids,
            "attention_mask": input_ids.ne(pad_id).long(),
            "labels": pad_sequence(labels, batch_first=True, padding_value=-100),
        }
