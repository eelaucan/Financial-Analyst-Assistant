#%%
import os
import torch
from transformers import (AutoTokenizer, 
                          AutoModelForCausalLM, 
                          GenerationConfig
                          )
from peft import PeftModel

basemodel = "Qwen/Qwen2.5-1.5B-Instruct" 
adapter_dir = "/Users/elaucan/LLM_Project/financial-analyst-assistant-model"

def get_device():
    if torch.cuda.is_available():  # eğer model cuda destekli bir makine ile çalışıyorsa
        return "cuda"
    if torch.backends.mps.is_available():  # eğer model benimki gibi cuda destekli olmayan bir makine ile çalışıyorsa
        return "mps" 
    return "cpu"

def load_model_and_tokenizer(basemodel, adapter_dir, merge_lora=True):
    device = get_device()

    if device == "cuda":
        torch_dtype = torch.float16
    elif device == "mps": 
        torch_dtype = torch.float16
    else:
        torch_dtype = torch.float32

    tokenizer = AutoTokenizer.from_pretrained(basemodel, trust_remote_code=True)

    base = AutoModelForCausalLM.from_pretrained(
        basemodel,
        torch_dtype=torch_dtype,
        low_cpu_mem_usage=True,
        trust_remote_code=True
    )

    model = PeftModel.from_pretrained(base, adapter_dir, torch_dtype=torch_dtype)

    if merge_lora:
        model = model.merge_and_unload()

    if device in ("cuda", "mps"):
        model.to(device)
    model.eval()

    return model, tokenizer, device

def generate(model, tokenizer, device, messages,
             max_new_tokens=1024, temperature=0.2, top_p=0.95, repetition_penalty=1.1):

    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    inputs = tokenizer(prompt, return_tensors="pt").to(device)

    gen_cfg = GenerationConfig(
        max_new_tokens=max_new_tokens,
        do_sample=(temperature > 0.0),
        temperature=temperature,
        top_p=top_p,
        repetition_penalty=repetition_penalty,
        pad_token_id=tokenizer.eos_token_id,
        eos_token_id=tokenizer.eos_token_id
    )

    with torch.no_grad():
        output_ids = model.generate(**inputs, generation_config=gen_cfg)

    gen_ids = output_ids[0, inputs["input_ids"].shape[1]:]
    text = tokenizer.decode(gen_ids, skip_special_tokens=True)
    return text.strip()

if __name__ == "__main__":
    model, tokenizer, device = load_model_and_tokenizer(basemodel, adapter_dir, merge_lora=True)

    print("ready")
    history = [{"role": "system", "content": "you are an assistant"}]

    while True:
        try:
            user_msg = input("User: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break

        if user_msg.lower() in {"/exit", "exit", "quit", "/quit", "bye", "/bye"}:
            print("see you later!!!")
            break

        history.append({"role": "user", "content": user_msg})
        reply = generate(model, tokenizer, device, history)
        history.append({"role": "assistant", "content": reply})
        print(f"Assistant: {reply}\n")

# %%
