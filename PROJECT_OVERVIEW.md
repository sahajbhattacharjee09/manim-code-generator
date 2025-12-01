# Manim Code Generation Project - Overview

## 🎯 Project Goal
Fine-tune an open-source language model (Qwen2.5-Coder-0.5B) to generate Manim animation code from natural language instructions.

---

## 📋 What This Project Does

Your project takes natural language instructions like:
- "Create a circle that transforms into a square"
- "Animate a triangle rotating 90 degrees"
- "Add a text label 'Hello' at coordinates (0, 0)"

And generates working Python code using the Manim library that creates those animations.

---

## 🏗️ Project Architecture

### **1. Base Model**
- **Model**: `Qwen/Qwen2.5-Coder-0.5B` (a small code-generation model from Qwen)
- **Size**: 0.5 billion parameters (lightweight, fast)
- **Purpose**: Pre-trained on code, good at understanding programming tasks

### **2. Fine-Tuning Approach**
- **Method**: LoRA (Low-Rank Adaptation) - efficient fine-tuning
- **Why LoRA?**: 
  - Only trains a small subset of parameters (much faster)
  - Requires less GPU memory
  - Prevents catastrophic forgetting of general code knowledge

### **3. Training Data**
- **Format**: CSV files (`data/train.csv`, `data/test.csv`)
- **Structure**: 
  - `instruction`: Natural language description
  - `output`: Complete Manim code snippet
- **Example**:
  ```
  instruction: "Create a circle with radius 2"
  output: "from manim import *\nclass MyScene(Scene):\n    def construct(self):\n        circle = Circle(radius=2, color=BLUE)\n        self.add(circle)"
  ```

---

## 🔄 How It Works - Step by Step

### **Phase 1: Training (`scripts/train.py`)**

1. **Load Training Data**
   ```python
   train_df = pd.read_csv('data/train.csv')
   ```
   - Reads instruction-output pairs from CSV

2. **Format Training Examples**
   - Each example is formatted as:
     ```
     Below is an instruction that describes a task. Write Manim code that appropriately completes the request.
     
     ### Instruction:
     {instruction}
     
     ### Response:
     ```python
     {output}
     ```
     ```
   - This teaches the model the expected input-output format

3. **Tokenize Data**
   - Converts text to token IDs the model understands
   - Max length: 512 tokens
   - Creates labels for training (same as input_ids for causal LM)

4. **Apply LoRA**
   - Adds trainable adapters to specific layers:
     - `q_proj`, `k_proj`, `v_proj`, `o_proj` (attention layers)
     - `gate_proj`, `up_proj`, `down_proj` (MLP layers)
   - LoRA rank (r=16): Controls adapter size
   - LoRA alpha (16): Scaling factor

5. **Train the Model**
   - **Batch size**: 2 per device
   - **Gradient accumulation**: 4 steps (effective batch size = 8)
   - **Learning rate**: 2e-4
   - **Epochs**: 3
   - **Optimizer**: AdamW
   - **No FP16**: Disabled to avoid gradient scaling issues

6. **Save Fine-Tuned Model**
   - Saves to `./models/qwen2.5-coder-0.5b-finetuned/`
   - Includes both model weights and tokenizer

### **Phase 2: Inference (`scripts/inference.py` or `scripts/generate_better.py`)**

1. **Load Fine-Tuned Model**
   ```python
   model = AutoModelForCausalLM.from_pretrained("./models/qwen2.5-coder-0.5b-finetuned")
   ```

2. **Create Prompt**
   - Formats user instruction into a prompt similar to training format
   - Example:
     ```
     Create a Manim animation for: {instruction}
     
     Write complete Python code using the Manim library.
     
     ```python
     from manim import *
     
     class Animation(Scene):
         def construct(self):
     ```

3. **Generate Code**
   - Uses model's `generate()` method
   - **Parameters**:
     - `max_new_tokens`: 200-300 (how much code to generate)
     - `temperature`: 0.7 (creativity/randomness)
     - `top_p`: 0.9 (nucleus sampling)
     - `repetition_penalty`: 1.1 (reduces repetition)

4. **Extract Code**
   - Parses generated text to extract code between ```python and ```
   - Saves to output file

### **Phase 3: Code Correction (Optional - `scripts/correct_code.py`)**

- Fixes common issues:
  - Replaces deprecated Manim functions (`ShowCreation` → `Create`)
  - Ensures proper imports
  - Adds class structure if missing

---

## 📁 Project Structure

```
Test-FYP/
├── data/
│   ├── train.csv          # Training examples (instruction, output)
│   └── test.csv           # Test examples
├── models/
│   └── qwen2.5-coder-0.5b-finetuned/  # Fine-tuned model
├── scripts/
│   ├── train.py           # Main training script
│   ├── inference.py       # Basic inference
│   ├── generate_better.py # Improved inference with better prompts
│   ├── correct_code.py    # Post-processing code fixes
│   ├── base_model.py      # Downloads base model
│   └── ...
├── outputs/               # Generated Manim code files
└── requirements.txt       # Python dependencies
```

---

## 🚀 How to Achieve Your Goal

### **Step 1: Prepare Your Data**
1. Create CSV files with columns: `instruction` and `output`
2. Each row = one training example
3. **Tips for good data**:
   - Include diverse Manim operations (shapes, animations, text, etc.)
   - Use consistent code style
   - Cover common use cases
   - Include edge cases

### **Step 2: Set Up Environment**
```bash
# Activate virtual environment
# Install dependencies
pip install -r requirements.txt
```

### **Step 3: Train the Model**
```bash
python scripts/train.py
```

**What happens:**
- Loads base model from HuggingFace
- Applies LoRA adapters
- Trains on your data
- Saves fine-tuned model

**Monitor training:**
- Watch for loss decreasing
- Check GPU memory usage
- Training logs every 10 steps

### **Step 4: Test the Model**
```bash
# Basic inference
python scripts/inference.py --instruction "Create a rotating square" --output outputs/test.py

# Better inference (improved prompts)
python scripts/generate_better.py --instruction "Create a rotating square" --output outputs/test.py
```

### **Step 5: Evaluate & Iterate**
1. **Test generated code**:
   ```bash
   manim -pql outputs/test.py
   ```
2. **Identify issues**:
   - Syntax errors
   - Missing imports
   - Incorrect Manim API usage
3. **Improve**:
   - Add more training data covering problematic cases
   - Adjust training hyperparameters
   - Improve prompt formatting
   - Use code correction script

---

## 🔧 Key Components Explained

### **LoRA (Low-Rank Adaptation)**
- **What**: Adds small trainable matrices to existing layers
- **Why**: Efficient fine-tuning (trains ~1% of parameters)
- **How**: 
  - Original weight: `W`
  - LoRA adds: `W + BA` where `B` and `A` are low-rank matrices
  - Only `B` and `A` are trained, `W` stays frozen

### **Causal Language Modeling**
- Model predicts next token given previous tokens
- Training: learns to predict the next token in the sequence
- Inference: generates tokens one by one

### **Prompt Engineering**
- The format you use in training must match inference
- Your current format:
  ```
  ### Instruction:
  {instruction}
  
  ### Response:
  ```python
  {code}
  ```
  ```
- This teaches the model the expected structure

---

## 🎓 Best Practices for Success

### **1. Data Quality**
- ✅ **Good**: Clear, specific instructions
- ✅ **Good**: Complete, runnable code examples
- ❌ **Bad**: Vague instructions
- ❌ **Bad**: Incomplete or broken code

### **2. Training**
- Start with 3 epochs (you're doing this)
- Monitor loss - should decrease steadily
- If loss plateaus, try:
  - More data
  - Different learning rate
  - More epochs

### **3. Generation**
- Adjust `temperature`:
  - Lower (0.3-0.5): More deterministic, consistent
  - Higher (0.7-1.0): More creative, varied
- Adjust `max_new_tokens`:
  - Too low: Incomplete code
  - Too high: Unnecessary tokens, slower

### **4. Evaluation**
- Test on diverse examples
- Check both syntax and correctness
- Measure success rate
- Track common failure patterns

---

## 🐛 Common Issues & Solutions

### **Issue 1: Model generates gibberish**
- **Cause**: Model not trained enough or bad data
- **Fix**: 
  - Train for more epochs
  - Check data quality
  - Verify prompt format matches training

### **Issue 2: Generated code has syntax errors**
- **Fix**: 
  - Use `correct_code.py` for post-processing
  - Add more examples with correct syntax
  - Increase `max_new_tokens` if code is cut off

### **Issue 3: Model doesn't follow instructions**
- **Fix**:
  - Improve prompt clarity
  - Add more diverse training examples
  - Fine-tune prompt format

### **Issue 4: Out of memory**
- **Fix**:
  - Reduce `per_device_train_batch_size`
  - Increase `gradient_accumulation_steps` to maintain effective batch size
  - Use smaller model or quantization

---

## 📊 Current Status

Based on your code:
- ✅ Training pipeline is set up
- ✅ LoRA configuration looks good
- ✅ Inference scripts are ready
- ✅ Code correction utilities exist
- ⚠️ Model may need more training data or epochs
- ⚠️ Generated code quality can be improved with better prompts/data

---

## 🎯 Next Steps to Improve

1. **Expand Training Data**
   - Add more diverse Manim examples
   - Include complex animations
   - Cover edge cases

2. **Improve Prompts**
   - Experiment with different prompt formats
   - Add examples in prompt (few-shot learning)
   - Make instructions more specific

3. **Better Evaluation**
   - Create test suite
   - Measure code correctness
   - Track improvement metrics

4. **Advanced Techniques**
   - Try different LoRA ranks
   - Experiment with learning rates
   - Use validation set for early stopping
   - Consider larger base models if needed

---

## 📚 Key Concepts Summary

| Concept | What It Means |
|---------|---------------|
| **Fine-tuning** | Training a pre-trained model on specific task data |
| **LoRA** | Efficient fine-tuning method that trains only small adapters |
| **Causal LM** | Model that predicts next token in sequence |
| **Tokenization** | Converting text to numbers model understands |
| **Prompt Engineering** | Designing input format to get desired output |
| **Generation Parameters** | Settings controlling how model generates text |

---

## 💡 Understanding Your Code Flow

```
User Instruction
    ↓
[Inference Script] → Creates Prompt
    ↓
[Fine-Tuned Model] → Generates Code
    ↓
[Code Extraction] → Parses Output
    ↓
[Optional: Code Correction] → Fixes Issues
    ↓
Generated Manim Code File
    ↓
Run with: manim -pql file.py
```

---

This project is a great example of **transfer learning** - taking a general code model and specializing it for Manim animations. The LoRA approach makes it efficient and practical even with limited resources!

