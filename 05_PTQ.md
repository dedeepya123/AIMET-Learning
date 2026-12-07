# Lesson 5: Post Training Quantization (PTQ)

## Objective

Understand what Post Training Quantization (PTQ) is, why it is needed, and how AIMET uses QuantSim to perform PTQ.

---

# What is PTQ?

Post Training Quantization (PTQ) is the process of determining quantization parameters for a model **after training is already complete**.

The model is not retrained.

Instead, AIMET determines:

```text
Min
Max
Scale
Offset
```

for all quantizers inserted into the model.

---

# Why Is PTQ Needed?

Suppose we have a trained model:

```text
FP32 Model
```

and we want:

```text
INT8 Model
```

Before quantizing, AIMET needs to answer:

```text
How should floating-point values
be mapped to integer values?
```

Example:

```text
Tensor Values

[-5, 5]
```

Should become:

```text
INT8 Range

[-128, 127]
```

To perform this mapping AIMET needs:

```text
Min
Max
Scale
Offset
```

These values are called:

```text
Encodings
```

PTQ is essentially the process of finding these encodings.

---

# PTQ Mental Model

A common misconception is:

```text
PTQ = Quantization
```

A more accurate mental model is:

```text
PTQ = Calibration + Encoding Computation
```

The primary goal is:

```text
Determine good encodings
without retraining.
```

---

# Why Do We Need Calibration?

Weights are static.

AIMET can directly inspect them.

Example:

```text
Weight Tensor

[-0.8, 1.2]
```

The range can be computed immediately.

---

Activations are different.

Activation values depend on:

```text
Input Data
```

Example:

```text
Input A
→ Activation range [-2,4]

Input B
→ Activation range [-4,8]

Input C
→ Activation range [-3,5]
```

Therefore AIMET must observe:

```text
Real Representative Inputs
```

before determining activation encodings.

This process is called:

```text
Calibration
```

---

# Why AIMET ONNX Is Recommended For PTQ

AIMET supports:

```text
aimet_torch

aimet_onnx
```

For PTQ, AIMET recommends:

```text
aimet_onnx
```

for several reasons.

---

## Captured Graph

The ONNX graph is fixed.

Benefits:

```text
Graph Optimization

Cleaner Quantization

More Predictable Behavior
```

---

## Better Alignment With Deployment

Typical deployment flow:

```text
PyTorch
    ↓
ONNX
    ↓
QAIRT / QNN
```

Working directly with ONNX reduces mismatches between simulation and deployment.

---

## Reduced Quantizer Information Loss

Sometimes:

```text
1 PyTorch Operation
```

becomes:

```text
Multiple ONNX Operations
```

during export.

If quantization is performed before export:

```text
Quantizer Information
```

may not align with the final ONNX graph.

This can result in:

```text
Simulation Accuracy

≠

On-Target Accuracy
```

Using AIMET ONNX minimizes this problem.

---

# PTQ Workflow

The PTQ workflow can be summarized as:

```text
FP32 Model
      ↓
Create QuantSim
      ↓
Calibration
      ↓
Compute Encodings
      ↓
Evaluate
      ↓
Export
```

---

# Step 1: Create QuantSim Model

Start with a pretrained floating-point model.

```text
FP32 Model
```

Create a QuantSim model:

```python
sim = QuantizationSimModel(...)
```

Internally:

```text
FP32 Model
      ↓
Insert Quantizers
      ↓
QuantSim Model
```

At this stage:

```text
Quantizers Exist

Encodings Do Not Exist Yet
```

---

# Step 2: Create Calibration Callback

AIMET now requires representative data.

Examples:

```text
Training Dataset Samples

Validation Dataset Samples

Calibration Dataset Samples
```

Typically:

```text
500 - 1000 samples
```

are sufficient.

The goal is not training.

The goal is:

```text
Observe Tensor Distributions
```

---

# Step 3: Compute Encodings

This is the core PTQ step.

Example:

```python
sim.compute_encodings(...)
```

During calibration:

```text
Inputs
    ↓
Model
    ↓
Tensor Statistics Collected
```

Example:

```text
Attention Output

[-5.4, 3.2]

[-4.9, 4.1]

[-6.0, 3.7]
```

For each quantizer AIMET computes:

```text
Min

Max

Scale

Offset
```

These values become the quantization encoding.

---

# Important Insight

When engineers say:

```text
Run PTQ
```

they usually mean:

```text
Run Calibration

Compute Encodings
```

using a chosen quantization scheme.

---

# Which Quantization Scheme Is Used?

The quantization scheme determines:

```text
How Min And Max
Are Selected
```

Examples:

```text
TF

TF Enhanced

Percentile
```

---

## TF (Min-Max)

Uses:

```text
Observed Minimum

Observed Maximum
```

directly.

Example:

```text
Values:

[-100, 5]
```

Encoding:

```text
Min = -100

Max = 5
```

---

## TF Enhanced

Searches for a range that minimizes quantization error.

Instead of:

```text
Observed Min/Max
```

it tries to find:

```text
Best Min/Max
```

for lower overall error.

---

## Percentile

Ignores extreme outliers.

Example:

```text
Observed Values

[-100, 5]
```

may become:

```text
Min = -15

Max = 5
```

if that better represents most tensor values.

---

# What Happens After Min And Max Are Chosen?

Once:

```text
Min

Max
```

are determined:

```text
Scale

Offset
```

can be computed mathematically.

Therefore:

```text
Quantization Scheme
         ↓
Choose Min/Max
         ↓
Compute Scale
         ↓
Compute Offset
         ↓
Create Encoding
         ↓
Quantization Simulation
```

---

# Step 4: Evaluate

Once encodings exist:

```text
QuantSim Model
```

can be executed normally.

Compare:

```text
Floating Point Output

vs

QuantSim Output
```

Metrics could include:

```text
Accuracy

MSE

Cosine Similarity

Perplexity
```

For NanoV4:

```text
MPP vs QuantSim MSE
```

is the primary metric.

---

# Step 5: Export

If results are acceptable:

```python
sim.export(...)
```

exports the model.

---

## What Gets Exported?

### Model

A clean model with quantization simulation nodes removed.

---

### Encodings File

A JSON file containing:

```text
Activation Encodings

Weight Encodings
```

including:

```text
Min

Max

Scale

Offset
```

for every quantized tensor.

---

# Relationship Between QuantSim And PTQ

A very important concept:

```text
QuantSim
```

is the framework.

```text
PTQ
```

is one use of QuantSim.

Think of it as:

```text
QuantSim
      ↓
Calibration
      ↓
Encoding Computation
      ↓
PTQ
```

---

# PTQ vs QAT

## PTQ

```text
Train Model
     ↓
Compute Encodings
     ↓
Quantize
```

No retraining.

Fast.

Widely used.

---

## QAT

```text
Train Model
     ↓
Insert Quantizers
     ↓
Continue Training
     ↓
Learn Under Quantization
```

Requires retraining.

Typically provides better accuracy recovery.

More computationally expensive.

---

# PTQ Applied To NanoV4

For NanoV4 Text Model, the current focus is:

---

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
Activation Encoding Strategies

Activation Sensitivity
```

and measure:

```text
MPP vs QS MSE
```

---

# End-to-End PTQ Flow

```text
FP32 Model
     ↓
Create QuantSim
     ↓
Insert Quantizers
     ↓
Run Calibration Dataset
     ↓
Compute Encodings
(Min, Max, Scale, Offset)
     ↓
Apply QDQ Simulation
     ↓
Evaluate Quantized Accuracy
     ↓
Export Model + Encodings
     ↓
Deploy
```

---

# Key Takeaways

1. PTQ stands for Post Training Quantization.
2. PTQ does not retrain the model.
3. The primary goal of PTQ is to compute quantization encodings.
4. Calibration data is required mainly for activation quantization.
5. `compute_encodings()` is the central PTQ step.
6. Quantization schemes such as TF, TF Enhanced, and Percentile determine how Min and Max are selected.
7. Once Min and Max are known, Scale and Offset are computed automatically.
8. QuantSim is the mechanism AIMET uses to perform PTQ.
9. After PTQ, AIMET exports the model and encodings for deployment.
10. For NanoV4, PTQ experiments focus on understanding how different encoding strategies affect MPP vs QuantSim MSE.
