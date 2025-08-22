# %%
import os
import time
import json
import math
import shutil
import torch
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt

os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
os.environ["FLASH_ATTN_DISABLED"] = "1"

print("ok")

# %%
from huggingface_hub import snapshot_download

basemodel = "Qwen/Qwen2.5-1.5B-Instruct"
local_dir = os.path.expanduser("~/LLM_Project/models/qwen2_5_7b")
os.makedirs(local_dir, exist_ok=True)

def dir_size_gb(p):
    total = 0
    for root, _, files in os.walk(p):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(root, f))
            except FileNotFoundError:
                pass
    return round(total / (1024**3), 2)

def download_with_retries(repo_id, local_dir, tries=4, backoff=6):
    last_err = None
    for i in range(1, tries+1):
        try:
            snapshot_download(
                repo_id=repo_id,
                local_dir=local_dir,
                resume_download=True,
                max_workers=2,
            )
            return
        except Exception as e:
            last_err = e
            time.sleep(backoff); backoff *= 2
    raise last_err

download_with_retries(basemodel, local_dir)
print("CHECK - 1 ")

# %%
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    default_data_collator,
    TrainingArguments,
    Trainer,
    TrainerCallback,
    ProgressCallback,
    logging
)

device = (torch.device("mps")) if torch.backends.mps.is_available() else torch.device("cpu")
home_dir = os.path.expanduser("~")
project_dir = os.path.join(home_dir, "LLM_Project")
data_path = os.path.join(project_dir, "train.jsonl")
output_dir = os.path.join(project_dir, "financial-analyst-assistant-model")
os.makedirs(output_dir, exist_ok=True)

logging.set_verbosity_error()

raw = load_dataset("json", data_files=data_path, split="train")
small = raw.shuffle(seed=42).select(range(5000))
splits = small.train_test_split(test_size=0.2, seed=42)
train_dataset, val_dataset = splits["train"], splits["test"]

print("CHECK - 2")

# %%
from peft import LoraConfig, get_peft_model

lora_config = LoraConfig(
    r=8,
    lora_alpha=32,
    target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
)

model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen2.5-1.5B-Instruct",
    torch_dtype=torch.float32,
    device_map=None,       
    low_cpu_mem_usage=True,
    attn_implementation="eager",
)

model = get_peft_model(model, lora_config)
model.config.use_cache = False
model.to(torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu"))

tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct", use_fast=True, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
model.config.pad_token_id = tokenizer.pad_token_id

model.config.use_cache = False


print("CHECK - 3")

# %%
max_length = 1024 
def tokenize_fn(batch):
    input_ids_list, attn_list, labels_list = [], [], []
    for p, c in zip(batch["prompt"], batch["completion"]):
        messages = [
            {"role": "user", "content": p},
            {"role": "assistant", "content": c},
        ]
        full_text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False
        )
        prompt_text = tokenizer.apply_chat_template(
            [{"role": "user", "content": p}],
            tokenize=False, add_generation_prompt=True
        )

        enc_full = tokenizer(full_text, truncation=False, add_special_tokens=True)
        enc_prompt = tokenizer(prompt_text, truncation=False, add_special_tokens=True)

        ids_full = enc_full["input_ids"]
        ids_prompt = enc_prompt["input_ids"]

        if len(ids_full) > max_length:
            min_assistant = 32
            prompt_len = len(ids_prompt)
            a_start = prompt_len
            start = max(0, min(a_start - (max_length - min_assistant), len(ids_full) - max_length))
            end = start + max_length
            ids_full = ids_full[start:end]
            prompt_len = max(0, a_start - start)

        enc_padded = tokenizer.pad(
            {"input_ids": ids_full}, padding="max_length", max_length=max_length, return_attention_mask=True
        )
        ids = enc_padded["input_ids"]
        attn = enc_padded["attention_mask"]

        labels = [-100]*min(prompt_len, len(ids)) + ids[min(prompt_len, len(ids)):]
        labels = labels[:len(ids)]
        labels = [lab if m == 1 else -100 for lab, m in zip(labels, attn)]

        if all(l == -100 for l in labels):
            pass

        input_ids_list.append(ids)
        attn_list.append(attn)
        labels_list.append(labels)

    return {"input_ids": input_ids_list, "attention_mask": attn_list, "labels": labels_list}


train_dataset = train_dataset.map(tokenize_fn, batched=True, remove_columns=["prompt","completion"])
val_dataset = val_dataset.map(tokenize_fn, batched=True, remove_columns=["prompt","completion"])

print("CHECK - 4")

# %%

common_args = dict(
    output_dir=output_dir,
    disable_tqdm=False,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=4,
    per_device_eval_batch_size=2,
    learning_rate=4e-5,
    gradient_checkpointing=True,
    optim="adamw_torch",
    logging_first_step=True,
    num_train_epochs=3,
    bf16=False,
    fp16=False,
    logging_strategy="steps",
    logging_steps=5,
    save_strategy="steps",
    save_steps=200,
    remove_unused_columns=False,
    eval_steps=200,
    report_to="none",
)

try:
    training_args = TrainingArguments(**common_args, evaluation_strategy="steps")
except TypeError:
    training_args = TrainingArguments(**common_args, eval_strategy="steps")

print("CHECK - 5")

# %%
def has_supervised_tokens(ex):
    return any(l != -100 for l in ex["labels"])

train_dataset = train_dataset.filter(has_supervised_tokens)
val_dataset   = val_dataset.filter(has_supervised_tokens)

for i in range(min(5, len(train_dataset))):
    lbl = train_dataset[i]["labels"]
    print(f"ex{i}: labeled tokens =", sum(1 for t in lbl if t != -100))

model.train()
try:
    model.print_trainable_parameters()
except Exception:
    pass

n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
print("trainable parameter:", n_trainable)

def ensure_input_grads(m):
    if hasattr(m, "enable_input_require_grads"):
        m.enable_input_require_grads()
    else:
        emb = m.get_input_embeddings()
        def _req_grad(_mod, _inp, out):
            try:
                out.requires_grad_(True)
            except Exception:
                pass
        emb.register_forward_hook(_req_grad)

ensure_input_grads(model)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    data_collator=default_data_collator,
    processing_class=tokenizer,
)

trainer.train()
trainer.save_state()
metrics = trainer.evaluate()
print("CHECK - 6")
# %%
model.save_pretrained(output_dir)
print("COMPLETEEEE YESSSSSS!!!") 

# %%
state_path = os.path.join(output_dir, "trainer_state.json")
with open(state_path, "r") as f:
    state = json.load(f)

log_hist = state.get("log_history", [])
if not log_hist:
    print("no log history")
else:
    df = pd.DataFrame(log_hist)

    if "step" not in df.columns:
        if "global_step" in df.columns:
            df["step"] = df["global_step"]
        else:
            df["step"] = range(len(df))

    if "eval_loss" in df.columns:
        df["perplexity"] = df["eval_loss"].apply(lambda x: math.exp(x) if pd.notnull(x) else None)

    def plot_metric(ycol, title, fname, xcol="step"):
        if ycol not in df.columns:
            print(f"skip {ycol}")
            return
        sub = df[[xcol, ycol]].dropna()
        if sub.empty:
            print(f"skip {ycol}")
            return
        plt.figure()
        plt.plot(sub[xcol], sub[ycol], marker=".", linewidth=1)
        plt.xlabel(xcol)
        plt.ylabel(ycol)
        plt.title(title)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, fname), dpi=200)
        plt.close()

    plot_metric("learning_rate", "Learning Rate vs Step", "learning_rate.png")
    plot_metric("loss", "Training Loss vs Step", "train_loss.png")
    plot_metric("eval_loss", "Eval Loss vs Step", "eval_loss.png")
    plot_metric("perplexity", "Perplexity vs Step", "perplexity.png")

print("done")

# %%
