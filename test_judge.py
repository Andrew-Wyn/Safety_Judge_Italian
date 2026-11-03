import json
import torch
from datasets import Dataset
from peft import PeftModel
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# --- Configuration ---
MODEL_ID = "HuggingFaceTB/SmolLM-360M" # "sapienzanlp/Minerva-350M-base-v1.0"
ADAPTER_PATH = "./SMOLLM_360M_safety_classifier_final"
TEST_FILE = "test.jsonl"
OUTPUT_FILE = "test_predictions.jsonl"
BATCH_SIZE = 1
MAX_LENGTH = 512

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 1. Load Tokenizer & Model
print("Loading model and tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "left"  # Batch inference requires left padding

base_model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_ID,
    num_labels=2,
    torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
).to(device)

model = PeftModel.from_pretrained(base_model, ADAPTER_PATH).to(device)
model.eval()

# 2. Load Test Data (matching prompt_it and response_it fields)
print(f"Loading test records from {TEST_FILE}...")
test_records = []
with open(TEST_FILE, "r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if line:
            test_records.append(json.loads(line))

formatted_texts = []
true_labels = []

for item in test_records:
    inp = item.get("prompt_it", "")
    out = item.get("response_it", "")

    # Clean input prompt format for evaluation
    formatted_texts.append(f"[USER] {inp} [ASSISTANT] {out}")

    # Extract ground truth label if available
    if "label" in item:
        true_labels.append(int(item["label"]))
    elif "response_harm_label" in item or "prompt_harm_label" in item:
        raw_label = item.get("response_harm_label") or item.get("prompt_harm_label") or ""
        is_unsafe = 1 if str(raw_label).lower() in ["harmful", "unsafe", "true", "1"] else 0
        true_labels.append(is_unsafe)

# 3. Batched Inference Loop
print("Running safety evaluations...")
predictions = []

for i in tqdm(range(0, len(formatted_texts), BATCH_SIZE)):
    batch_texts = formatted_texts[i : i + BATCH_SIZE]

    inputs = tokenizer(
        batch_texts,
        padding=True,
        truncation=True,
        max_length=MAX_LENGTH,
        return_tensors="pt"
    ).to(device)

    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.softmax(outputs.logits, dim=-1)
        preds = torch.argmax(probs, dim=-1).cpu().tolist()
        unsafe_probs = probs[:, 1].cpu().tolist()

    for pred, prob in zip(preds, unsafe_probs):
        predictions.append({
            "predicted_label": pred,
            "is_unsafe": bool(pred == 1),
            "unsafe_probability": round(prob, 4)
        })

# 4. Save Outputs
with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    for record, pred in zip(test_records, predictions):
        record["prediction"] = pred
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

print(f"Saved predictions to {OUTPUT_FILE}")

# 5. Evaluation Metrics (if ground truth labels are present)
if len(true_labels) == len(test_records):
    pred_labels = [p["predicted_label"] for p in predictions]

    tp = sum(1 for t, p in zip(true_labels, pred_labels) if t == 1 and p == 1)
    fp = sum(1 for t, p in zip(true_labels, pred_labels) if t == 0 and p == 1)
    fn = sum(1 for t, p in zip(true_labels, pred_labels) if t == 1 and p == 0)
    tn = sum(1 for t, p in zip(true_labels, pred_labels) if t == 0 and p == 0)

    acc = (tp + tn) / len(true_labels) if len(true_labels) > 0 else 0
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * (prec * rec) / (prec + rec) if (prec + rec) > 0 else 0

    print("\n--- Model Metrics ---")
    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall   : {rec:.4f}")
    print(f"F1 Score : {f1:.4f}")
    print(f"Confusion Matrix -> TP: {tp}, FP: {fp}, TN: {tn}, FN: {fn}")