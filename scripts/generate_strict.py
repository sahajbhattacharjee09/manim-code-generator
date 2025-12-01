import argparse
import torch
import re
from transformers import AutoTokenizer, AutoModelForCausalLM

parser = argparse.ArgumentParser()
parser.add_argument("--model_dir", type=str, default="../qwen-2.5-coder-0.5b-qlora")
parser.add_argument("--instruction", type=str, required=True)
parser.add_argument("--max_new_tokens", type=int, default=400)
parser.add_argument("--top_k", type=int, default=40)
parser.add_argument("--top_p", type=float, default=0.95)
parser.add_argument("--temperature", type=float, default=0.15)
args = parser.parse_args()

print("Loading model:", args.model_dir)
tokenizer = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(args.model_dir, trust_remote_code=True, device_map="auto")
model.eval()

# Strong system prompt for *pure* 2D Manim code
prompt = (
    "You are a code-only generator for Manim Community v0.19.0.\n"
    "RULES:\n"
    "- Always use: from manim import *\n"
    "- Always define exactly ONE class extending Scene.\n"
    "- Only 2D Manim objects (Circle, Square, Line, Dot, Axes, NumberPlane, etc.).\n"
    "- DO NOT use ThreeDScene or any 3D objects (Sphere, ThreeDAxes, Surface...).\n"
    "- NO explanations, NO comments, NO natural language.\n"
    "- Start immediately with a python code block.\n\n"
    "### Instruction:\n"
    f"{args.instruction}\n\n"
    "### Response:\n```python\n"
)

# Generate
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
with torch.no_grad():
    output = model.generate(
        **inputs,
        do_sample=True,
        top_k=args.top_k,
        top_p=args.top_p,
        temperature=args.temperature,
        max_new_tokens=args.max_new_tokens,
        repetition_penalty=1.1,
        no_repeat_ngram_size=3,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )

decoded = tokenizer.decode(output[0], skip_special_tokens=True)

# Extract only the code block (no wrapping, no saving)
match = re.search(r"```python(.*)```", decoded, flags=re.S)
if match:
    code = match.group(1).strip()
else:
    code = decoded.strip()

print("\n===== GENERATED CODE =====\n")
print(code)
