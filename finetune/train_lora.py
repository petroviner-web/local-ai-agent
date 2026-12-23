"""Phase 6, step 4: LoRA fine-tuning of the student (Qwen3 1.7B) on a free cloud GPU.

Where: Google Colab (Runtime -> Change runtime type -> T4 GPU) or Kaggle (GPU T4, Internet on).
This PC's GTX 1650 (4 GB) cannot train; it only runs the finished model.

In a notebook cell:
    !pip install -q unsloth            # Apache-2.0; pulls torch, transformers, trl, peft
    # upload train_lora.py, sft_train.jsonl, sft_val.jsonl (Files panel on the left), then:
    !python train_lora.py

What comes out (download these two):
    student-q4_k_m.gguf   the merged model, 4-bit quantized for Ollama (~1.1 GB)
    lora_adapter/         the LoRA weights alone (~70 MB): a backup, and proof of what was trained

Ideas in this file, in order:
  - QLoRA: the base model is loaded in 4 bits and frozen; only small LoRA matrices (rank 16) next to
    every attention and MLP layer are trained. ~1% of the weights, so it fits a free 16 GB T4.
  - The conversations are rendered with Qwen3's own chat template, tools included, with thinking off,
    because the agent calls the model that way.
  - Loss only on the assistant's turns: the student learns what to SAY (tool calls and answers),
    not to predict the system prompt, the question or the search results.
"""
# ruff: noqa: I001  (unsloth must be imported before transformers/trl, so the import order is on purpose)

import json
import math

from unsloth import FastLanguageModel  # import first: it patches transformers for speed
from datasets import Dataset
from transformers import DataCollatorForSeq2Seq
from trl import SFTConfig, SFTTrainer

BASE = "unsloth/Qwen3-1.7B"          # same weights as Qwen/Qwen3-1.7B (Apache-2.0), packaged for Unsloth
MAX_LEN = 4096                       # the agent's context in Ollama; longer runs are left out
EPOCHS = 2
SEED = 42

model, tokenizer = FastLanguageModel.from_pretrained(BASE, max_seq_length=MAX_LEN, load_in_4bit=True)
model = FastLanguageModel.get_peft_model(
    model, r=16, lora_alpha=32, lora_dropout=0.0, bias="none",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    use_gradient_checkpointing="unsloth", random_state=SEED)

ASSISTANT = tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)
END = tokenizer.convert_tokens_to_ids("<|im_end|>")


def encode(row: dict) -> dict:
    """Tokens of the whole conversation; labels = -100 (ignored) everywhere except assistant turns."""
    text = tokenizer.apply_chat_template(row["messages"], tools=row["tools"], tokenize=False,
                                         enable_thinking=False)
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    labels = [-100] * len(ids)
    i = 0
    while i < len(ids):
        if ids[i:i + len(ASSISTANT)] == ASSISTANT:
            start = i + len(ASSISTANT)
            end = start
            while end < len(ids) and ids[end] != END:
                end += 1
            labels[start:end + 1] = ids[start:end + 1]   # the answer and its <|im_end|>
            i = end
        i += 1
    return {"input_ids": ids, "attention_mask": [1] * len(ids), "labels": labels}


def load(path: str) -> Dataset:
    rows = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
    encoded = [encode(r) for r in rows]
    keep = [e for e in encoded if len(e["input_ids"]) <= MAX_LEN]
    print(f"{path}: {len(rows)} conversations, {len(rows) - len(keep)} longer than {MAX_LEN} tokens left out, "
          f"longest kept {max(len(e['input_ids']) for e in keep)} tokens")
    return Dataset.from_list(keep)


train, val = load("sft_train.jsonl"), load("sft_val.jsonl")
# Sanity check worth looking at once: what the model is trained to say in the first example.
first = train[0]
print("--- trained tokens of example 0 ---")
print(tokenizer.decode([t for t, lab in zip(first["input_ids"], first["labels"], strict=True) if lab != -100])[:800])

batch, accum = 2, 8                   # 16 conversations per optimizer step
steps = math.ceil(len(train) / (batch * accum)) * EPOCHS
trainer = SFTTrainer(
    model=model, tokenizer=tokenizer, train_dataset=train, eval_dataset=val,
    data_collator=DataCollatorForSeq2Seq(tokenizer, padding=True, label_pad_token_id=-100),
    args=SFTConfig(
        per_device_train_batch_size=batch, gradient_accumulation_steps=accum, num_train_epochs=EPOCHS,
        learning_rate=2e-4, lr_scheduler_type="cosine", warmup_steps=max(1, steps // 20),
        optim="adamw_8bit", weight_decay=0.01, logging_steps=5,
        eval_strategy="steps", eval_steps=max(1, steps // 6), per_device_eval_batch_size=2,
        save_strategy="no", seed=SEED, output_dir="out", report_to="none",
        dataset_kwargs={"skip_prepare_dataset": True}, remove_unused_columns=False))
print(f"{len(train)} train / {len(val)} val conversations, {steps} optimizer steps")
stats = trainer.train()
print(stats)
print("final val loss:", trainer.evaluate().get("eval_loss"))

model.save_pretrained("lora_adapter")
tokenizer.save_pretrained("lora_adapter")
# Merge LoRA into the base model and write a 4-bit GGUF for Ollama (Unsloth builds llama.cpp for this).
model.save_pretrained_gguf("student", tokenizer, quantization_method="q4_k_m")
print("done: download student/*.gguf and the lora_adapter folder")
