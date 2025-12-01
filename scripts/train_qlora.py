"""
train_qlora.py — FINAL FIXED VERSION
Loads: amritanshu05/manim-auto-dataset
Model: Qwen/Qwen2.5-Coder-0.5B
Quantization: 4-bit (QLoRA)
"""

import os
import math
import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    DataCollatorForLanguageModeling,
    TrainingArguments,
    Trainer,
)
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training
)


MODEL_NAME = "Qwen/Qwen2.5-Coder-0.5B"
OUTPUT_DIR = "./qwen-2.5-coder-0.5b-qlora"
MAX_LENGTH = 256
BATCH_SIZE = 2
GRAD_ACCUM = 8
LR = 2e-4
EPOCHS = 3
LORA_R = 16
LORA_ALPHA = 16
LORA_DROPOUT = 0.05

print("Torch:", torch.__version__, "| CUDA:", torch.cuda.is_available())

# ------------------------------------------
# LOAD DATASET
# ------------------------------------------
print("Loading HuggingFace dataset: amritanshu05/manim-auto-dataset")
raw = load_dataset("amritanshu05/manim-auto-dataset")

print("Dataset splits:", raw.keys())
sample_split = list(raw.keys())[0]
cols = raw[sample_split].column_names
print("Columns:", cols)

# Find instruction & output columns automatically
def detect_cols(example):
    keys = list(example.keys())
    lower = {k.lower(): k for k in keys}
    instr = lower.get("instruction") or lower.get("input") or keys[0]
    out = lower.get("output") or lower.get("response") or keys[1]
    return instr, out

instr_col, out_col = detect_cols(raw[sample_split][0])
print("Using:", instr_col, out_col)

# Convert dataset → single text field
def format_row(example):
    return {
        "text": (
            "Below is an instruction that describes a task.\n"
            "Write Manim code that correctly completes the request.\n\n"
            "### Instruction:\n"
            f"{example[instr_col]}\n\n"
            "### Response:\n"
            "```python\n"
            f"{example[out_col]}\n"
            "```"
        )
    }

print("Formatting dataset...")
ds = raw.map(format_row, remove_columns=cols)

# ------------------------------------------
# LOAD TOKENIZER
# ------------------------------------------
print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# ------------------------------------------
# 4-BIT QUANTIZATION CONFIG
# ------------------------------------------
bnb_cfg = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
)

# ------------------------------------------
# LOAD MODEL (QLoRA)
# ------------------------------------------
print("Loading model in 4-bit QLoRA...")
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    quantization_config=bnb_cfg,
    device_map="auto",
    trust_remote_code=True,
)

print("Preparing model for k-bit training...")
model = prepare_model_for_kbit_training(model)

if hasattr(model, "gradient_checkpointing_enable"):
    model.gradient_checkpointing_enable()
if hasattr(model.config, "use_cache"):
    model.config.use_cache = False

# ------------------------------------------
# APPLY LoRA
# ------------------------------------------
print("Applying LoRA adapters...")

lora_cfg = LoraConfig(
    r=LORA_R,
    lora_alpha=LORA_ALPHA,
    target_modules=[
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj"
    ],
    lora_dropout=LORA_DROPOUT,
    bias="none",
    task_type="CAUSAL_LM",
)

model = get_peft_model(model, lora_cfg)

# Count trainable params
def print_trainable(model):
    trainable = 0
    total = 0
    for _, p in model.named_parameters():
        total += p.numel()
        if p.requires_grad:
            trainable += p.numel()
    print(f"Trainable: {trainable} / {total} ({100*trainable/total:.2f}%)")

print_trainable(model)

# ------------------------------------------
# TOKENIZE DATA
# ------------------------------------------
print("Tokenizing dataset...")

def tokenize_batch(batch):
    tokenized = tokenizer(
        batch["text"],
        truncation=True,
        padding="max_length",
        max_length=MAX_LENGTH,
    )
    labels = []
    pad = tokenizer.pad_token_id
    for ids in tokenized["input_ids"]:
        labels.append([(t if t != pad else -100) for t in ids])
    tokenized["labels"] = labels
    return tokenized

tokenized = ds.map(tokenize_batch, batched=True, remove_columns=["text"])

# ------------------------------------------
# TRAINING ARGS
# ------------------------------------------
data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    per_device_train_batch_size=BATCH_SIZE,
    gradient_accumulation_steps=GRAD_ACCUM,
    learning_rate=LR,
    num_train_epochs=EPOCHS,
    fp16=True,
    logging_steps=20,
    save_strategy="no",
    report_to="none",
    optim="adamw_torch",
    remove_unused_columns=False,
)

# ------------------------------------------
# TRAINER
# ------------------------------------------
eval_split = tokenized.get("test") or tokenized.get("validation")

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized["train"],
    eval_dataset=eval_split,
    data_collator=data_collator,
    tokenizer=tokenizer,
)

steps = math.ceil(len(tokenized["train"]) / (BATCH_SIZE * GRAD_ACCUM) * EPOCHS)
print(f"Training samples: {len(tokenized['train'])}")
print(f"Effective batch size: {BATCH_SIZE * GRAD_ACCUM}")
print(f"Total steps: {steps}")

print("Starting training…")
trainer.train()

print("Saving model to:", OUTPUT_DIR)
model.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)

print("🎉 Training done!")
