import os
import argparse
import torch
from datasets import Dataset, load_dataset
from peft import LoraConfig, get_peft_model, TaskType
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    DataCollatorForSeq2Seq,
    EarlyStoppingCallback
)

from safety_common import build_completion, build_prompt_ids, get_targets, load_records

MAX_LENGTH = 4096   # was 512

def show_sample(tokenizer, ex, max_prompt_chars=600):
    ids, labels = ex["input_ids"], ex["labels"]
    n_prompt = next((i for i, l in enumerate(labels) if l != -100), len(labels))

    prompt = tokenizer.decode(ids[:n_prompt])
    completion = tokenizer.decode(ids[n_prompt:])

    if len(prompt) > max_prompt_chars:
        half = max_prompt_chars // 2
        prompt = f"{prompt[:half]} [...] {prompt[-half:]}"

    DIM, GREEN, BOLD, RESET = "\033[2m", "\033[92m", "\033[1m", "\033[0m"
    line = "─" * 80
    print(f"\n{BOLD}{line}\n SAMPLE  |  {len(ids)} tokens  "
          f"({n_prompt} prompt, masked  +  {len(ids) - n_prompt} completion, supervised)\n{line}{RESET}")
    print(f"{DIM}{prompt}{RESET}")
    print(f"{GREEN}{BOLD}{completion}{RESET}")
    print(f"{BOLD}{line}{RESET}\n")


def main(args):
    model_id = args.model_id
    model_name = model_id.split("/")[-1]
    mode = args.mode

    training_language = args.training_language

    if training_language == "it":
        ## ITALIAN DATASET 
        # Build rows; records without the needed label(s) are skipped
        # ds = load_records("train.jsonl")
        ds = load_dataset("ItalianNarratives/wildguardmix-Italian", "wildguardtrain")["train"]
        rows, skipped = [], 0
        for rec in ds:
            targets = get_targets(rec, mode)
            if targets is None:
                skipped += 1
                continue

            rows.append({
                "prompt": rec.get("prompt_it", ""),
                "response": rec.get("response_it", ""),
                "targets": targets,
            })
        print(f"ITALIAN DATA | Mode: {mode} | usable examples: {len(rows)} | skipped (missing label): {skipped}")
        dataset = Dataset.from_list(rows)
        ## ----------------
    elif training_language == "en":
        ds = load_dataset("allenai/wildguardmix", "wildguardtrain")["train"]
        rows, skipped = [], 0
        for rec in ds:
            targets = get_targets(rec, mode)
            if targets is None:
                skipped += 1
                continue
            rows.append({
                "prompt": rec["prompt"],
                "response": rec["response"],
                "targets": targets,
            })
        print(f"ENGLISH DATA | Mode: {mode} | usable examples: {len(rows)} | skipped (missing label): {skipped}")
        dataset = Dataset.from_list(rows)
    else:
        raise Exception("training languages: [it|en]")


    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    def preprocess_function(ex):
        prompt_ids = build_prompt_ids(tokenizer, ex, mode, MAX_LENGTH)
        completion = build_completion(ex["targets"], mode)
        comp_ids = tokenizer(completion, add_special_tokens=False)["input_ids"] + [tokenizer.eos_token_id]
        input_ids = prompt_ids + comp_ids
        # loss only on the generated part (label(s) + [END]), not on the prompt
        labels = [-100] * len(prompt_ids) + comp_ids
        return {
            "input_ids": input_ids,
            "attention_mask": [1] * len(input_ids),
            "labels": labels,
        }

    tokenized_dataset = dataset.map(preprocess_function, remove_columns=dataset.column_names)

    # show one random example
    show_sample(tokenizer, tokenized_dataset[0], max_prompt_chars=600)

    full_ft = args.finetune == "full"

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    )
    model.config.pad_token_id = tokenizer.pad_token_id

    if full_ft:
        model.config.use_cache = False          # required with gradient checkpointing
        model.gradient_checkpointing_enable()   # big activation-memory saving
        total = sum(p.numel() for p in model.parameters())
        print(f"FULL FINE-TUNING | trainable params: {total:,} (100%)")
    else:
        peft_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=32,
            lora_alpha=64,
            lora_dropout=0,
            target_modules=[
                "q_proj", "k_proj", "v_proj", "o_proj",
                "gate_proj", "up_proj", "down_proj",
            ],
        )
        model = get_peft_model(model, peft_config)
        model.print_trainable_parameters()

    run_name = f"{model_name}_safety_{mode}_{args.finetune}"

    lr = args.learning_rate or (2e-5 if full_ft else 2e-4)

    world_size = int(os.environ.get("WORLD_SIZE", 1))
    per_device_bs = args.per_device_bs
    target_bs = 128
    grad_accum = max(1, target_bs // (per_device_bs * world_size))

    print("DEVICE BS:", per_device_bs)

    training_args = TrainingArguments(
        output_dir=f"./models/{run_name}_results_{training_language}",
        per_device_train_batch_size=per_device_bs,
        gradient_accumulation_steps=grad_accum,
        learning_rate=lr,
        num_train_epochs=2,
        lr_scheduler_type="linear",
        warmup_ratio=0.3,
        weight_decay=0.0,
        max_grad_norm=1.0,
        bf16=True,
        logging_steps=10,
        save_strategy="epoch",
        save_only_model=full_ft,     # skip huge optimizer-state checkpoints
        seed=42,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset,
        data_collator=DataCollatorForSeq2Seq(tokenizer, padding=True, label_pad_token_id=-100),
    )
    trainer.train()

    out_dir = f"./models/{run_name}_final_{training_language}"
    trainer.save_model(out_dir)
    tokenizer.save_pretrained(out_dir)
    print(f"Saved {'full model' if full_ft else 'adapter'} to {out_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-m", "--model_id", required=True)
    parser.add_argument(
        "--mode", choices=["single", "dual"], default="single",
        help="single: '... [LABEL] safe/unsafe [END]'; "
             "dual: '... [PROMPT_LABEL] safe/unsafe [RESPONSE_LABEL] safe/unsafe [END]'",
    )
    parser.add_argument("--training_language")
    parser.add_argument(
        "--finetune", choices=["lora", "full"], default="lora",
        help="lora: train LoRA adapters only; full: update all model weights",
    )
    parser.add_argument("--learning_rate", type=float, default=None,
                        help="default: 1e-4 for lora, 1e-5 for full")
    parser.add_argument("--per_device_bs", type=int, default=1)

    main(parser.parse_args())