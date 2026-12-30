"""加载 Stage 1 的 Projector，描述一张留出的 COCO 图片或指定图片。"""

import argparse
from pathlib import Path

import torch
from transformers import AutoTokenizer

from dataset import DEFAULT_CHECKPOINT, DEFAULT_ROOT, caption_prompt, load_coco, load_image
from mini_vlm import MiniVLM


def question_prompt(tokenizer, question) -> list[int]:
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": question}],
        add_generation_prompt=True,
    )

@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_ROOT)
    source = parser.add_mutually_exclusive_group()
    #source.add_argument("--image", type=Path, help="自定义图片路径，无需 COCO 标注")
    source.add_argument("--index", type=int, default=0, help="留出集图片下标，默认 0")
    parser.add_argument("--max-new-tokens", type=int, default=50)
    args = parser.parse_args()

    # if args.image is None:
    #     path, references = load_coco(args.data_root, test=True)[args.index]
    # else:
    #     path, references = args.image, []

    device = "cuda" if torch.cuda.is_available() else "cpu"
    weights = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = MiniVLM()
    model.projector.load_state_dict(weights)
    model.to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained(model.llm.name_or_path)
    
    image_path = ""
    while True:
        max_new_tokens = args.max_new_tokens
        image_path = input("input image path:  ")
        if image_path == "":
            # 没图时传则输入问题，相当于直接调用语言模型
            pixels=None
            input_ids = torch.tensor([question_prompt(tokenizer,input("input question🙋:  "))], device=device)
            max_new_tokens = 1024
        else:
            pixels = load_image(image_path).unsqueeze(0).to(device)
            input_ids = torch.tensor([caption_prompt(tokenizer)], device=device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            output_ids = model.generate_my(
                pixel_values=pixels,
                input_ids=input_ids,
                attention_mask=torch.ones_like(input_ids),
                max_new_tokens=max_new_tokens,
            )
        # MiniVLM 使用 inputs_embeds 生成，返回的序列不含 prompt。
        print(f"Image: {image_path}")
        print("Prediction🤖:", tokenizer.decode(output_ids[0], skip_special_tokens=True).strip())#跳过<|im_end|>

if __name__ == "__main__":
    main()
