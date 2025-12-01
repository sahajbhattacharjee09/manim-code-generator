# Quick Start Guide - Manim Code Generator

## 🚀 Quick Commands

### 1. Train Your Model
```bash
# Make sure you're in the project directory
python scripts/train.py
```

**What to expect:**
- Model downloads from HuggingFace (first time only)
- Training progress logs every 10 steps
- Model saves to `./models/qwen2.5-coder-0.5b-finetuned/`
- Takes time depending on your GPU and data size

### 2. Generate Manim Code
```bash
# Basic generation
python scripts/inference.py --instruction "Create a rotating circle" --output outputs/my_animation.py

# Better generation (recommended)
python scripts/generate_better.py --instruction "Create a rotating circle" --output outputs/my_animation.py
```

### 3. Test Generated Code
```bash
# Render the animation
manim -pql outputs/my_animation.py

# Options:
# -p: Preview (open video)
# -ql: Quality low (faster)
# -qm: Quality medium
# -qh: Quality high (slower)
```

### 4. Fix Generated Code (if needed)
```bash
python scripts/correct_code.py outputs/my_animation.py
# Creates: outputs/my_animation_corrected.py
```

---

## 📝 Example Workflow

### Complete Example:
```bash
# 1. Generate code
python scripts/generate_better.py --instruction "Create a square that transforms into a circle" --output outputs/transform.py

# 2. Check the generated code
cat outputs/transform.py

# 3. Fix any issues (optional)
python scripts/correct_code.py outputs/transform.py

# 4. Test the animation
manim -pql outputs/transform.py
```

---

## 🔍 Understanding Your Data Format

### Training Data (`data/train.csv`)
```csv
instruction,output
"Create a circle with radius 2","from manim import *\nclass MyScene(Scene):\n    def construct(self):\n        circle = Circle(radius=2, color=BLUE)\n        self.add(circle)"
```

**Key Points:**
- `instruction`: What you want (natural language)
- `output`: Complete Manim code (must be valid Python)
- Use `\n` for newlines in CSV
- Code should be complete and runnable

### Adding More Training Data
1. Open `data/train.csv`
2. Add new rows with instruction-output pairs
3. Make sure code is correct and follows Manim conventions
4. Retrain the model

---

## ⚙️ Configuration Options

### Training Parameters (in `scripts/train.py`)

**LoRA Settings:**
```python
lora_config = LoraConfig(
    r=16,              # Rank (higher = more parameters, more capacity)
    lora_alpha=16,     # Scaling factor
    lora_dropout=0,    # Dropout (0 = no dropout)
)
```

**Training Settings:**
```python
training_args = TrainingArguments(
    per_device_train_batch_size=2,    # Increase if you have more GPU memory
    gradient_accumulation_steps=4,    # Effective batch = 2 * 4 = 8
    learning_rate=2e-4,               # Lower = slower but more stable
    num_train_epochs=3,               # More epochs = more training
)
```

### Generation Parameters (in `scripts/inference.py`)

```python
outputs = self.model.generate(
    max_new_tokens=200,        # How much code to generate
    temperature=0.7,           # 0.1-0.3: deterministic, 0.7-1.0: creative
    top_p=0.9,                 # Nucleus sampling threshold
    repetition_penalty=1.1,    # Higher = less repetition
)
```

---

## 🐛 Troubleshooting

### Problem: "CUDA out of memory"
**Solution:**
- Reduce `per_device_train_batch_size` to 1
- Increase `gradient_accumulation_steps` to 8 (keeps same effective batch size)

### Problem: Generated code is incomplete
**Solution:**
- Increase `max_new_tokens` to 300 or 400
- Check if prompt is too long (reduce instruction length)

### Problem: Model generates same code every time
**Solution:**
- Increase `temperature` to 0.8 or 0.9
- Add `do_sample=True` (already in your code)

### Problem: Generated code has errors
**Solution:**
1. Use `correct_code.py` to fix common issues
2. Add more training examples with correct syntax
3. Check your training data quality

### Problem: Model doesn't understand instructions
**Solution:**
- Add more diverse training examples
- Make sure training data format matches inference prompt format
- Train for more epochs

---

## 📊 Monitoring Training

Watch for these in training logs:
- **Loss**: Should decrease over time (e.g., 2.5 → 1.8 → 1.2)
- **Learning rate**: Automatically scheduled
- **Steps**: Total steps = (samples / batch_size) * epochs

**Good signs:**
- ✅ Loss steadily decreasing
- ✅ No NaN or Inf values
- ✅ GPU utilization high (80%+)

**Bad signs:**
- ❌ Loss increasing
- ❌ Loss not changing
- ❌ Out of memory errors

---

## 🎯 Tips for Better Results

1. **More Data = Better Model**
   - Aim for 500+ training examples
   - Include diverse scenarios

2. **Consistent Code Style**
   - Use same formatting in all examples
   - Follow Manim best practices

3. **Clear Instructions**
   - Be specific: "Create a blue circle with radius 2" vs "make a circle"
   - Include details: colors, positions, durations

4. **Test Regularly**
   - Test after each training run
   - Keep track of what works and what doesn't

5. **Iterate**
   - Add examples for cases that fail
   - Retrain with improved data

---

## 📁 File Locations

| File | Purpose |
|------|---------|
| `scripts/train.py` | Train the model |
| `scripts/inference.py` | Generate code (basic) |
| `scripts/generate_better.py` | Generate code (improved) |
| `scripts/correct_code.py` | Fix common code issues |
| `data/train.csv` | Training data |
| `data/test.csv` | Test data |
| `models/qwen2.5-coder-0.5b-finetuned/` | Fine-tuned model |
| `outputs/` | Generated code files |

---

## 🔄 Typical Development Cycle

```
1. Add/Update Training Data
        ↓
2. Train Model (scripts/train.py)
        ↓
3. Generate Test Code (scripts/generate_better.py)
        ↓
4. Test Animation (manim -pql)
        ↓
5. Identify Issues
        ↓
6. Fix Data/Training (back to step 1)
```

---

## 💻 Example Training Data Ideas

Add these to improve your model:

```csv
instruction,output
"Create a bouncing ball animation","from manim import *\nclass Bounce(Scene):\n    def construct(self):\n        ball = Circle(radius=0.5, color=RED, fill_opacity=1)\n        self.play(ball.animate.shift(UP*2), rate_func=there_and_back)\n        self.wait()"
"Animate text appearing letter by letter","from manim import *\nclass TextAppear(Scene):\n    def construct(self):\n        text = Text('Hello')\n        self.play(Write(text))\n        self.wait()"
"Create a graph of y = x^2","from manim import *\nclass GraphScene(Scene):\n    def construct(self):\n        axes = Axes(x_range=[-3,3], y_range=[0,9])\n        graph = axes.plot(lambda x: x**2, color=BLUE)\n        self.add(axes, graph)\n        self.wait()"
```

---

## 🎓 Learning Resources

- **Manim Documentation**: https://docs.manim.community/
- **HuggingFace Transformers**: https://huggingface.co/docs/transformers
- **LoRA Paper**: For understanding the technique
- **Qwen2.5-Coder**: Model card on HuggingFace

---

Happy coding! 🚀

