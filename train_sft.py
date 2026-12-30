"""Stage 2：用 LLaVA-Instruct-80K 联合微调 Qwen 的 LoRA 和完整 Projector。"""

import argparse
import json
from pathlib import Path

import torch
from peft import PeftModel, LoraConfig, TaskType, get_peft_model
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoTokenizer

from dataset import DEFAULT_CHECKPOINT, load_image,LlavaInstruct
from mini_vlm import MiniVLM


def save_weights(model, output_dir: Path, step: int):
    output_dir.mkdir(parents=True, exist_ok=True)
    model.llm.save_pretrained(output_dir / "lora")
    torch.save(model.projector.state_dict(), output_dir / "projector.pt")
    print(f"Step {step} | Saved LoRA and Projector: {output_dir}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path(r"D:\dataset\coco2017"))
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT, help="Stage 1 的 Projector")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).with_name("sft"))
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4, help="LoRA 学习率")
    parser.add_argument("--projector-lr", type=float, default=2e-5)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-steps", type=int, help="限制优化器更新次数，用于试跑")
    parser.add_argument("--resume", type=Path, help="Resume from a checkpoint directory, e.g. sft/checkpoint-3000")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = MiniVLM()
    projector_path = args.resume / "projector.pt" if args.resume else args.checkpoint
    model.projector.load_state_dict(torch.load(projector_path, map_location="cpu", weights_only=True))
    tokenizer = AutoTokenizer.from_pretrained(model.llm.name_or_path)
    if device == "cuda":
        model.vision_encoder.to(torch.bfloat16)
        model.llm.to(torch.bfloat16)
    model.llm.config.use_cache = False
    if args.resume:
        model.llm = PeftModel.from_pretrained(model.llm, args.resume / "lora", is_trainable=True)
    else:
        model.llm = get_peft_model(model.llm, LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=16, lora_alpha=32,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        ))
    model.llm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.to(device).train()
    model.vision_encoder.eval()
    model.llm.print_trainable_parameters()
    optimizer = torch.optim.AdamW([
        {"params": [p for p in model.llm.parameters() if p.requires_grad], "lr": args.lr},
        {"params": model.projector.parameters(), "lr": args.projector_lr},
    ])

    dataset = LlavaInstruct(args.data_root, tokenizer)
    step = start_epoch = start_batch = 0
    order = None
    if args.resume:
        state = torch.load(args.resume / "training_state.pt", map_location="cpu", weights_only=True)
        step, start_epoch, start_batch = state["step"], state["epoch"], state["next_batch"]
        order = state.get("order")
        if order is None:
            print("Legacy checkpoint: original shuffle order unavailable; some samples may repeat or be skipped.")
        elif (len(order), state["batch_size"], state["grad_accum"]) != (len(dataset), args.batch_size, args.grad_accum):
            parser.error("Resume with the same dataset size, --batch-size and --grad-accum as the checkpoint.")
        optimizer.load_state_dict(state["optimizer"])
        del state
        print(f"Resuming {args.resume} | Step {step}, epoch {start_epoch + 1}, completed batches {start_batch}")
        if args.max_steps is not None and step >= args.max_steps:
            parser.error("--max-steps is a global limit and must exceed the checkpoint step.")

    print(f"Device: {device} | Conversations: {len(dataset):,}")
    for epoch in range(start_epoch, args.epochs):
        # Save the full permutation, but only load images for the remaining batches.
        if order is None:
            order = torch.randperm(len(dataset)).tolist()
        loader = DataLoader(
            dataset, batch_size=args.batch_size, sampler=order[start_batch * args.batch_size:],
            num_workers=args.workers, collate_fn=dataset.collate_fn, pin_memory=device == "cuda",
        )
        total_batches = start_batch + len(loader)
        progress = tqdm(loader, initial=start_batch, total=total_batches, desc=f"Epoch {epoch + 1}/{args.epochs}")
        for i, batch in enumerate(progress, start=start_batch):
            if i % args.grad_accum == 0:
                group_size = min(args.grad_accum, total_batches - i)
            batch = {key: value.to(device, non_blocking=True) for key, value in batch.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                loss = model(**batch).loss
            (loss / group_size).backward()
            if (i + 1) % args.grad_accum == 0 or i + 1 == total_batches:
                optimizer.step()
                optimizer.zero_grad()
                step += 1
                if step % 1000 == 0:
                    checkpoint_dir = args.output_dir / f"checkpoint-{step}"
                    save_weights(model, checkpoint_dir, step)
                    torch.save({
                        "step": step, "epoch": epoch, "next_batch": i + 1,
                        "order": order, "batch_size": args.batch_size, "grad_accum": args.grad_accum,
                        "optimizer": optimizer.state_dict(),
                    }, checkpoint_dir / "training_state.pt")
                progress.set_postfix(step=step, loss=f"{loss.item():.4f}")
                if step == args.max_steps:
                    break

        start_batch, order = 0, None
        save_weights(model, args.output_dir, step)
        if step == args.max_steps:
            break


if __name__ == "__main__":
    main()
