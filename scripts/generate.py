# scripts/generate.py
import argparse
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

parser = argparse.ArgumentParser()
parser.add_argument("--model_dir", type=str, default="../qwen-2.5-coder-0.5b-qlora")
parser.add_argument("--prompt", type=str, required=True)
parser.add_argument("--top_k", type=int, default=40)
parser.add_argument("--temperature", type=float, default=0.2)
parser.add_argument("--max_new_tokens", type=int, default=256)
args = parser.parse_args()

print("Loading model from:", args.model_dir)

tokenizer = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)

model = AutoModelForCausalLM.from_pretrained(
    args.model_dir,
    trust_remote_code=True,
    device_map="auto"
)
model.eval()

input_ids = tokenizer(args.prompt, return_tensors="pt").to(model.device)

with torch.no_grad():
    output = model.generate(
        **input_ids,
        do_sample=False,
        top_k=args.top_k,
        temperature=args.temperature,
        max_new_tokens=args.max_new_tokens,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )

print("\n===== GENERATED OUTPUT =====\n")
print(tokenizer.decode(output[0], skip_special_tokens=True))
