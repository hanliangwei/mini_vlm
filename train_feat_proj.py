"""Stage 1：冻结 SigLIP 和 Qwen，用 COCO 英文描述训练 Projector。"""

import argparse
from itertools import islice
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoTokenizer

from dataset import DEFAULT_CHECKPOINT, DEFAULT_ROOT, CocoCaptions
from mini_vlm import MiniVLM


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--workers", type=int, default=2)
    # parser.add_argument("--max-steps", type=int, help="限制总训练步数，用于快速验证")
    parser.add_argument("--grad-accum", type=int, default=4, help="梯度累积步数")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = MiniVLM().to(device)
    model.vision_encoder.to(torch.bfloat16)
    model.llm.to(torch.bfloat16)
    model.llm.gradient_checkpointing_enable()  # 核心：大幅压低显存，消除 PCIe 溢出
    model.eval()
    model.projector.train()
    model.llm.config.use_cache = False
    tokenizer = AutoTokenizer.from_pretrained(model.llm.name_or_path)
    dataset = CocoCaptions(args.data_root, tokenizer)
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=args.workers, collate_fn=dataset.collate_fn,
        pin_memory=True,
        persistent_workers=args.workers > 0,
    )
    print(f"Device: {device} | Training pairs: {len(dataset):,}")
    optimizer = torch.optim.AdamW(model.projector.parameters(), lr=args.lr)
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)

    step = 0
    for epoch in range(args.epochs):
        steps = len(loader)
        # if args.max_steps is not None:
        #     steps = min(steps, args.max_steps - step)
        #     if steps <= 0:
        #         break
        progress = tqdm(islice(loader, steps), total=steps, desc=f"Epoch {epoch + 1}/{args.epochs}")
        for i, batch in enumerate(progress, start=1):
            batch = {name: tensor.to(device, non_blocking=True) for name, tensor in batch.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                loss = model(**batch).loss / args.grad_accum  # Loss 按累积步数缩放
            loss.backward()

            if i % args.grad_accum == 0 or i == steps:
                optimizer.step()
                optimizer.zero_grad()

            step += 1
            if step % 20 == 0:
                progress.set_postfix(loss=f"{loss.item() * args.grad_accum:.4f}")

        torch.save(model.projector.state_dict(), args.checkpoint)
        print(f"Step {step} | Saved projector: {args.checkpoint}")


if __name__ == "__main__":
    main()
