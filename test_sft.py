"""加载 Stage 2 的 LoRA 和 Projector，围绕同一张图片进行多轮对话。"""
import argparse
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoTokenizer

from dataset import load_image
from mini_vlm import MiniVLM


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sft-dir", type=Path, default=Path(__file__).with_name("sft"),
                        help="训练输出目录，包含 lora/ 和 projector.pt")
    parser.add_argument("--image", type=Path, help="初始图片路径，省略时进入纯文本对话")
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    projector = args.sft_dir / "projector.pt"
    adapter = args.sft_dir / "lora"
    if not projector.is_file() or not (adapter / "adapter_config.json").is_file():
        parser.error(f"{args.sft_dir} 中缺少 Stage 2 权重，请等待训练保存或指定 --sft-dir")

    device = "cuda" if torch.cuda.is_available() and args.device == "cuda" else "cpu"
    model = MiniVLM()
    tokenizer = AutoTokenizer.from_pretrained(model.llm.name_or_path)
    model.projector.load_state_dict(torch.load(projector, map_location="cpu", weights_only=True))
    model.llm = PeftModel.from_pretrained(model.llm, adapter)
    model.to(device).eval()

    pixels = load_image(args.image).unsqueeze(0).to(device) if args.image else None
    history = []
    print(f"当前图片：{args.image or '无（纯文本）'}")
    print("/image 图片路径 换图并清空历史 | /reset 清空历史保留图片 | /text 纯文本新会话 | /exit 退出")
    while True:
        try:
            question = input("你🙋：").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not question:
            continue
        if question == "/exit":
            break
        if question in ("/reset", "/text"):
            if question == "/text":
                pixels = None
            history.clear()
            print("历史已清空。" + ("保留当前图片。" if pixels is not None else "当前为纯文本模式。"))
            continue
        if question == "/image" or question.startswith("/image "):
            path = question[len("/image"):].strip().strip('"')
            if not path:
                print("用法：/image 图片路径")
                continue
            try:
                pixels = load_image(Path(path)).unsqueeze(0).to(device)
            except OSError as exc:
                print(f"无法读取图片，保留原会话：{exc}")
                continue
            history.clear()
            print(f"已切换图片：{path}")
            continue

        # 与训练一致：每次传入完整对话，图像前缀由 MiniVLM.generate 拼接一次。
        history.append({"role": "user", "content": question})
        input_ids = tokenizer.apply_chat_template(
            history, add_generation_prompt=True, return_tensors="pt",
        ).to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            output_ids = model.generate(
                pixel_values=pixels,
                input_ids=input_ids,
                attention_mask=torch.ones_like(input_ids),
                max_new_tokens=args.max_new_tokens,
                use_cache = True
            )
        # generate 使用 inputs_embeds，返回的序列不包含历史 prompt。
        answer = tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()
        history.append({"role": "assistant", "content": answer})
        print(f"助手🤖：{answer}")


if __name__ == "__main__":
    main()
  