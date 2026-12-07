# Lesson 2: AIMET Quantization Workflow and Optimization Strategy

## Objective

Understand AIMET's recommended workflow for quantizing models, diagnosing quantization issues, and improving the tradeoff between accuracy and performance.

This workflow helps answer the key deployment question:

> "What is the lowest precision at which my model can run while maintaining acceptable accuracy?"

---

# Why Quantization?

Running models in floating-point precision provides the best accuracy but comes with significant costs:

- Higher memory usage
- Higher latency
- Increased power consumption

Quantization reduces numerical precision to improve deployment efficiency.

Examples:

```text
FP32 → INT8
FP32 → INT4
```

Benefits:

✅ Faster inference

✅ Lower memory footprint

✅ Lower power consumption

✅ Better device utilization

Tradeoff:

❌ Some loss in model accuracy

---

# AIMET Workflow Overview

```text
PyTorch Model
      ↓
Convert To ONNX
      ↓
(Optional) Graph Optimization
      ↓
Post-Training Quantization
      ↓
QuantSim Evaluation
      ↓
Mixed Precision Optimization
      ↓
Advanced PTQ Techniques
      ↓
Quantization Aware Training (if needed)
      ↓
Export QDQ Model
      ↓
Deployment
```

---

# Step 0: Model Preparation

## Convert To ONNX

If the model is in PyTorch:

```python
torch.onnx.export(...)
```

is used to export it to ONNX.

Workflow:

```text
PyTorch
    ↓
ONNX
    ↓
AIMET ONNX
```

If an ONNX model already exists, this step can be skipped.

---

## Optional Graph Optimization

Before quantization:

```text
Graph Simplification
Constant Folding
Operator Fusion
```

may be applied.

Goal:

```text
Cleaner ONNX Graph
Better Quantization
```

---

# Step 1: Find Baseline Precision

This is the most important starting point.

## Goal

Determine:

> How much precision does this model actually need?

Using AIMET QuantSim, evaluate several precision configurations.

---

## Common Precision Formats

### w8a8

```text
INT8 Weights
INT8 Activations
```

Most efficient.

```text
Best Performance
Lowest Memory
Highest Quantization Risk
```

---

### w8a16

```text
INT8 Weights
INT16 Activations
```

Useful when activations are sensitive.

---

### w16a16

```text
INT16 Weights
INT16 Activations
```

Higher precision.

Often used as a near-floating-point reference.

---

### fp16

```text
FP16 Weights
FP16 Activations
```

Highest accuracy among deployment-friendly formats.

Lowest quantization impact.

---

# How To Interpret Results

Suppose results look like:

| Precision | Accuracy |
|------------|------------|
| w8a8 | Poor |
| w8a16 | Good |
| w16a16 | Good |
| fp16 | Good |

This suggests:

```text
Activation Quantization
is causing the problem.
```

because increasing activation precision fixed accuracy.

---

Another example:

| Precision | Accuracy |
|------------|------------|
| w8a8 | Poor |
| w8a16 | Poor |
| w16a16 | Good |
| fp16 | Good |

This suggests:

```text
Weight Quantization
is causing the problem.
```

because increasing weight precision fixed accuracy.

---

Third example:

| Precision | Accuracy |
|------------|------------|
| w8a8 | Poor |
| w8a16 | Poor |
| w16a16 | Poor |
| fp16 | Good |

This suggests:

```text
Model is highly sensitive
to quantization.
```

Potentially:

```text
Weight sensitive

Activation sensitive

Or both
```

---

# Key Insight

Step 1 is not trying to optimize the model.

Step 1 is diagnosing:

```text
Where is quantization hurting us?
```

---

# Step 2: Lite Mixed Precision (LiteMP)

After understanding sensitivity, AIMET provides a smarter strategy.

Observation:

```text
Not all layers are equally sensitive.
```

Typically:

```text
Most layers quantize well.
Few layers cause most errors.
```

---

# QuantAnalyzer

AIMET QuantAnalyzer identifies:

```text
Most Sensitive Layers
```

Example:

```text
Layer 15
Layer 42
Layer 78
```

might contribute most of the quantization error.

---

# LiteMP

LiteMP allows:

```text
Most Layers
      ↓
INT8

Sensitive Layers
      ↓
FP16
```

Example:

```text
95% Layers → INT8

5% Layers → FP16
```

Now we get:

```text
Nearly INT8 Performance

Close To FP16 Accuracy
```

---

# LiteMP Mental Model

Instead of:

```text
Entire Model = FP16
```

AIMET asks:

```text
Can only a few layers remain high precision?
```

Often the answer is yes.

---

# Step 3: Automatic Mixed Precision (AMP)

LiteMP is a manual strategy.

AMP automates the search.

---

## Goal

Find the best precision assignment automatically.

Example candidate set:

```text
w8a8

w8a16

fp16
```

AMP explores combinations and attempts to discover:

```text
Lowest Cost
Highest Accuracy
```

configuration.

---

# AMP Mental Model

LiteMP:

```text
Engineer picks layers.
```

AMP:

```text
AIMET searches automatically.
```

---

# Why AMP Exists

Consider:

```text
100 Layers
```

Possible precision combinations:

```text
Millions of possibilities
```

AMP searches this space intelligently.

---

# Step 4: Advanced Post-Training Quantization

Suppose:

```text
w8a16 performs poorly

w16a16 performs well
```

This indicates:

```text
Weights Are Sensitive
```

Now AIMET provides advanced PTQ techniques.

---

# AdaRound

One of the most important AIMET features.

Normal quantization uses simple rounding:

```text
1.7 → 2

1.3 → 1
```

AdaRound learns better rounding decisions.

Instead of:

```text
Mathematically Best
```

it seeks:

```text
Accuracy Best
```

rounding choices.

---

# Why AdaRound Works

The optimal quantized weight isn't always the nearest integer.

Small rounding changes can significantly improve accuracy.

AdaRound learns these better choices layer by layer.

---

# Workflow

```text
Apply AdaRound
      ↓
Repeat Step 1
      ↓
Repeat Step 2
      ↓
Repeat Step 3
```

---

# Step 5: Quantization Aware Training (QAT)

Most models can be quantized successfully using PTQ techniques.

Occasionally this is not enough.

Then:

```text
QAT
```

is used.

---

# What Is QAT?

Instead of quantizing after training:

```text
Train Model
     ↓
Quantize
```

QAT trains the model while simulating quantization.

```text
Train With Quantization
```

during optimization.

---

# Why QAT Works

The network learns:

```text
How To Survive Quantization
```

during training.

As a result:

```text
Accuracy Recovery
```

is usually better than PTQ alone.

---

# QAT Drawbacks

Compared to PTQ:

```text
More Compute

More Engineering Effort

More Hyperparameter Tuning

Longer Runtime
```

Therefore:

```text
PTQ First

QAT Last
```

is the recommended strategy.

---

# QDQ Model Export

After quantization is finalized:

```text
Quantized ONNX Model
```

is exported.

AIMET exports a:

```text
QDQ Model
```

containing:

```text
QuantizeLinear

DequantizeLinear
```

nodes.

These nodes explicitly define quantization behavior.

---

# Deployment

The exported model can run on:

```text
ONNX Runtime
```

or be passed into deployment toolchains such as:

```text
Qualcomm AI Runtime (QAIRT)

Qualcomm Neural Processing SDK

QNN
```

for execution on:

```text
HTP
DSP
NPU
```

targets.

---

# Complete Decision Tree

```text
Start
   ↓
Find Baseline Precision
   ↓
Accuracy Good?
   ├── Yes → Deploy
   │
   └── No
         ↓
Use QuantAnalyzer
         ↓
Use LiteMP
         ↓
Accuracy Good?
   ├── Yes → Deploy
   │
   └── No
         ↓
Use AMP
         ↓
Accuracy Good?
   ├── Yes → Deploy
   │
   └── No
         ↓
Apply AdaRound
         ↓
Repeat Analysis
         ↓
Still Not Good?
         ↓
Use QAT
         ↓
Deploy
```

---

# How This Applies To NanoV4

For NanoV4, our current task focuses on the earliest stages of this workflow.

Specifically:

## Weight Quantization Experiments

Compare:

```text
TF

TF Enhanced

Percentile
```

and measure:

```text
MPP vs QS MSE
```

for non-quantized parameters.

---

## Activation Quantization Experiments

Investigate:

```text
Activation Encoding Schemes

Activation Sensitivity
```

and their impact on:

```text
MPP vs QS MSE
```

---

## QuantAnalyzer

Use AIMET analysis tools to determine:

```text
Which layers contribute most
to quantization error.
```

---

# Key Takeaways

1. Quantization always involves a tradeoff between performance and accuracy.
2. Step 1 establishes a baseline by testing different precision formats.
3. Comparing w8a8, w8a16, w16a16, and fp16 reveals whether weights or activations are sensitive.
4. QuantAnalyzer identifies the layers most affected by quantization.
5. LiteMP selectively raises precision only for sensitive layers.
6. AMP automatically searches for the best mixed precision configuration.
7. AdaRound improves weight quantization through learned rounding decisions.
8. QAT is the most expensive but most powerful accuracy recovery technique.
9. The ultimate goal is to achieve the lowest precision that still satisfies accuracy requirements.
