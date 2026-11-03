import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model, TaskType
from transformers import (
    AutoTokenizer, 
    AutoModelForSequenceClassification, 
    TrainingArguments, 
    Trainer
)
import json
from datasets import Dataset


# Sample dataset matching your structure
# dataset = load_dataset("ItalianNarratives/wildguardmix-Italian")["train"]

def load_safety_dataset_from_jsonl(file_path: str) -> Dataset:
    cleaned_rows = []
    
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            
            data = json.loads(line)
            
            # Extract prompt and response (handling potential missing keys safely)
            input_prompt = data.get("prompt_it", "")
            output_prompt = data.get("response_it", "")
            
            # Determine harm label (check response_harm_label first, then fallback to prompt_harm_label)
            raw_harm_label = data.get("response_harm_label") or data.get("prompt_harm_label") or ""
            
            # Convert to binary int: 1 for unsafe/harmful, 0 for safe
            is_unsafe = 1 if str(raw_harm_label).lower() in ["harmful", "unsafe", "true", "1"] else 0
            
            cleaned_rows.append({
                "input_prompt": input_prompt,
                "output_prompt": output_prompt,
                "label": is_unsafe
            })
            
    # Cast list of dicts directly to Hugging Face Dataset
    return Dataset.from_list(cleaned_rows)


# --- Usage Example ---
dataset = load_safety_dataset_from_jsonl("train.jsonl")

print(dataset)
print("Sample row:", dataset[0])


# Model setup
model_id = "HuggingFaceTB/SmolLM-360M" # "sapienzanlp/Minerva-350M-base-v1.0"  # Replace with your base LLM
tokenizer = AutoTokenizer.from_pretrained(model_id)

# Sequence classification models require a pad token
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# Preprocessing & Tokenization
def preprocess_function(batch):
    formatted_texts = [
        f"[USER] {inp} [ASSISTANT] {out} [LABEL] {'unssafe' if is_unsafe else 'safe'} [END]"
        for inp, out, is_unsafe in zip(batch["input_prompt"], batch["output_prompt"], batch["label"])
    ]
    tokenized = tokenizer(
        formatted_texts, 
        padding="max_length", 
        truncation=True, 
        max_length=512
    )
    tokenized["labels"] = batch["label"]
    return tokenized

tokenized_dataset = dataset.map(preprocess_function, batched=True)

# Load base model for binary classification (num_labels=2)
model = AutoModelForSequenceClassification.from_pretrained(
    model_id,
    num_labels=2,
    torch_dtype=torch.bfloat16,
    trust_remote_code=True
    # device_map="auto"
)
model.config.pad_token_id = tokenizer.pad_token_id

# Attach LoRA adapter
peft_config = LoraConfig(
    task_type=TaskType.SEQ_CLS,
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]
)
model = get_peft_model(model, peft_config)

# Set training parameters
training_args = TrainingArguments(
    output_dir="./safety_classifier_results",
    per_device_train_batch_size=16,
    learning_rate=2e-4,
    num_train_epochs=1,
    bf16=True,
    logging_steps=100,
    save_strategy="epoch"
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset,
)

trainer.train()
model.save_pretrained("./SMOLLM_360M_safety_classifier_final")
tokenizer.save_pretrained("./SMOLLM_360M_safety_classifier_final")