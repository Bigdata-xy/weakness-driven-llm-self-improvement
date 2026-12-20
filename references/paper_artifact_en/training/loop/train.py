"""Stateful LoRA SFT: 15 rounds, 128 samples and 16 optimizer updates per round."""

import argparse
import os
from pathlib import Path
from common import read, write, validate, lr_at, digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--base", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--round", type=int, required=True)
    parser.add_argument("--parent")
    args = parser.parse_args()
    cfg = read(args.config)
    validate(cfg)
    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world != cfg["world_size"]:
        raise ValueError("Use the configured distributed world size")
    if not 1 <= args.round <= cfg["rounds"] or bool(args.parent) != (args.round > 1):
        raise ValueError("R1 starts from base; later rounds require a parent")
    out = Path(args.output)
    rows = read(args.data)
    if len(rows) != cfg["updates_per_round"] * cfg["effective_batch_size"]:
        raise ValueError("Training exposure differs from planned updates")
    if not all(r["accepted"] and r["private_guidance_removed"] for r in rows):
        raise ValueError("Unverified training data")
    import torch

    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    if not torch.distributed.is_initialized():
        torch.distributed.init_process_group(backend="nccl")
    conflict = [bool(out.exists() and list(out.iterdir())) if rank == 0 else None]
    torch.distributed.broadcast_object_list(conflict, src=0)
    if conflict[0]:
        raise ValueError("Refusing to overwrite partial or completed training")
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        Trainer,
        TrainingArguments,
        set_seed,
    )

    set_seed(cfg["training_seed"] + args.round)
    tokenizer = AutoTokenizer.from_pretrained(args.base, local_files_only=True)
    tokenizer.pad_token = tokenizer.eos_token
    data = []
    for row in rows:
        messages = row["messages"]
        if [m["role"] for m in messages] != ["system", "user", "assistant"]:
            raise ValueError("Invalid conversation")
        ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=False)
        prompt = tokenizer.apply_chat_template(
            messages[:2], tokenize=True, add_generation_prompt=True
        )
        if ids[: len(prompt)] != prompt:
            raise ValueError("Prompt token boundary mismatch")
        if len(ids) > cfg["max_length"] or len(ids) <= len(prompt):
            raise ValueError("Invalid token length; never truncate")
        data.append(
            dict(
                input_ids=ids,
                attention_mask=[1] * len(ids),
                labels=[-100] * len(prompt) + ids[len(prompt) :],
            )
        )

    def collate(examples):
        n = max(len(e["input_ids"]) for e in examples)
        return {
            k: torch.tensor(
                [
                    e[k]
                    + [tokenizer.pad_token_id if k == "input_ids" else -100 if k == "labels" else 0]
                    * (n - len(e[k]))
                    for e in examples
                ]
            )
            for k in ("input_ids", "attention_mask", "labels")
        }

    model = AutoModelForCausalLM.from_pretrained(
        args.base, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
    )
    model.config.use_cache = False
    parent = read(Path(args.parent) / "COMPLETE.json") if args.parent else None
    if parent:
        if parent["round"] != args.round - 1 or parent["config_sha256"] != digest(cfg):
            raise ValueError("Parent lineage or training configuration mismatch")
        model = PeftModel.from_pretrained(
            model, Path(args.parent) / "final_adapter", is_trainable=True
        )
    else:
        model = get_peft_model(
            model,
            LoraConfig(
                r=cfg["lora_rank"],
                lora_alpha=cfg["lora_alpha"],
                lora_dropout=cfg["lora_dropout"],
                bias="none",
                task_type="CAUSAL_LM",
                target_modules=cfg["target_modules"],
            ),
        )
    offset = parent["global_optimizer_step"] if parent else 0
    if offset != (args.round - 1) * cfg["updates_per_round"]:
        raise ValueError("Optimizer update lineage mismatch")
    train_args = TrainingArguments(
        output_dir=str(out),
        max_steps=cfg["updates_per_round"],
        num_train_epochs=cfg["num_train_epochs"],
        per_device_train_batch_size=cfg["micro_batch_size"],
        gradient_accumulation_steps=cfg["gradient_accumulation_steps"],
        learning_rate=cfg["learning_rate"],
        weight_decay=cfg["weight_decay"],
        max_grad_norm=cfg["max_grad_norm"],
        optim="adamw_torch_fused",
        lr_scheduler_type="constant",
        bf16=True,
        tf32=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        ddp_find_unused_parameters=False,
        save_strategy="no",
        logging_steps=1,
        report_to="none",
        seed=cfg["training_seed"] + args.round,
        data_seed=cfg["training_seed"] + args.round,
        dataloader_drop_last=False,
        remove_unused_columns=False,
    )
    trainer = Trainer(model=model, args=train_args, train_dataset=data, data_collator=collate)
    trainer.create_optimizer()
    names = [n for n, p in model.named_parameters() if p.requires_grad]
    if parent:
        if parent["parameter_names_sha256"] != digest(names):
            raise ValueError("Optimizer parameter order changed")
        # Load only trusted state written by this training program.
        trainer.optimizer.load_state_dict(
            torch.load(Path(args.parent) / "optimizer.pt", map_location="cpu", weights_only=True)
        )
        for state in trainer.optimizer.state.values():
            if int(state["step"]) != offset:
                raise ValueError("Optimizer moments did not continue")
    for group in trainer.optimizer.param_groups:
        group["initial_lr"] = cfg["learning_rate"]
    trainer.lr_scheduler = torch.optim.lr_scheduler.LambdaLR(
        trainer.optimizer, lambda step: lr_at(offset + step, cfg) / cfg["learning_rate"]
    )
    metrics = trainer.train().metrics
    if trainer.state.global_step != cfg["updates_per_round"]:
        raise RuntimeError("Wrong completed step count")
    if abs(trainer.state.epoch - cfg["num_train_epochs"]) > 1e-8:
        raise RuntimeError("Training did not complete exactly one epoch")
    trainer.save_model(str(out / "final_adapter"))
    trainer.save_state()
    if rank == 0:
        tokenizer.save_pretrained(out / "final_adapter")
        torch.save(trainer.optimizer.state_dict(), out / "optimizer.pt")
        write(
            out / "COMPLETE.json",
            dict(
                round=args.round,
                global_optimizer_step=offset + cfg["updates_per_round"],
                updates=trainer.state.global_step,
                exposed_samples=len(rows),
                config_sha256=digest(cfg),
                data_sha256=digest(rows),
                parameter_names_sha256=digest(names),
                metrics=metrics,
                lr_first_update=lr_at(offset, cfg),
                lr_last_update=lr_at(offset + cfg["updates_per_round"] - 1, cfg),
            ),
        )


if __name__ == "__main__":
    main()
