# Lesson 1: What is AIMET?

## Objective

Understand what AIMET is, why it exists, where it fits in the deployment pipeline, and what problems it solves.

---

# What is AIMET?

**AIMET (AI Model Efficiency Toolkit)** is Qualcomm's model optimization framework used to prepare neural networks for efficient deployment on edge devices.

It provides algorithms and tools that help reduce:

- Memory usage
- Compute cost
- Power consumption

while attempting to preserve model accuracy.

AIMET is most commonly used for:

- Quantization
- Quantization analysis
- Accuracy recovery
- Model debugging
- Pre-deployment optimization

---

# Why Do We Need AIMET?

Deep learning models are usually trained using floating-point representations.

Example:

```python
weight = 0.2345678
```

These models often use:

```text
FP32
FP16
BF16
```

However, deployment hardware such as:

- Qualcomm HTP
- DSP
- NPUs
- Mobile AI accelerators

prefer lower precision representations such as:

```text
INT8
INT4
```

because lower precision execution:

- Is faster
- Uses less memory
- Consumes less power
- Improves throughput

Simply converting a model from FP32 to INT8 can significantly degrade accuracy.

AIMET provides techniques that help minimize this degradation.

---

# Where AIMET Fits In The Deployment Flow

A useful way to think about AIMET is:

```text
Training
   ↓
AIMET
   ↓
Deployment Toolchain
   ↓
Device Execution
```

Example:

```text
PyTorch Model
      ↓
      AIMET
      ↓
Quantized Model
      ↓
QAIRT/QNN
      ↓
HTP Execution
```

AIMET is used before deployment to understand and reduce quantization error.

---

# Mental Model

A common misunderstanding is:

```text
AIMET = Quantization Library
```

A better way to think about it is:

```text
AIMET = Model Optimization Toolkit
```

Quantization is its most widely used feature, but AIMET also provides analysis and optimization techniques that improve deployment quality.

---

# Major Components of AIMET

## 1. Quantization Simulation (QuantSim)

### Purpose

Simulate quantized behavior before deploying to hardware.

Example:

```python
sim = QuantizationSimModel(...)
```

This allows us to compare:

```text
Floating-Point Output
        vs
Quantized Output
```

without generating deployment artifacts.

For NanoV4 experiments, this is how we can measure:

```text
MPP vs QS MSE
```

---

## 2. Encoding Generation

Before a tensor can be quantized, AIMET must determine:

```text
min
max
scale
offset
```

These values are called **encodings**.

Encodings define how floating-point values are mapped into integer values.

Different encoding strategies can significantly impact quantization quality.

Examples:

```text
post_training_tf

post_training_tf_enhanced

post_training_percentile
```

Understanding these schemes is one of the main goals of this project.

---

## 3. Quantization Analysis

A model's accuracy may degrade after quantization.

Knowing that accuracy dropped is useful, but knowing *why* it dropped is much more valuable.

AIMET analysis tools help answer questions such as:

```text
Which layer is most sensitive?

Which tensor contributes most error?

Are weights causing the issue?

Are activations causing the issue?
```

This allows targeted debugging instead of guesswork.

---

## 4. Accuracy Recovery Techniques

AIMET provides algorithms that attempt to recover accuracy lost during quantization.

### AdaRound

Learns improved rounding decisions for weights.

Goal:

```text
Reduce quantization error.
```

### Cross-Layer Equalization (CLE)

Adjusts weights across neighboring layers to make quantization more effective.

Goal:

```text
Reduce sensitivity to quantization.
```

### Bias Correction

Compensates for shifts introduced by quantization.

Goal:

```text
Recover lost accuracy.
```

---

# What Problem Does AIMET Solve?

Without AIMET:

```text
FP32 Model
      ↓
Quantize
      ↓
Deploy
      ↓
Accuracy Drops
      ↓
No Idea Why
```

With AIMET:

```text
FP32 Model
      ↓
QuantSim
      ↓
Measure Error
      ↓
Experiment With Quantization Schemes
      ↓
Analyze Sensitive Layers
      ↓
Reduce Error
      ↓
Deploy
```

AIMET turns quantization from a trial-and-error process into a measurable and debuggable workflow.

---

# Relevance To NanoV4 Project

For the NanoV4 Text Model, the primary AIMET areas of interest are:

## Weight Quantization

Explore how different quantization schemes affect:

```text
MPP vs QS MSE
```

for non-quantized parameters.

---

## Activation Quantization

Investigate whether different activation quantization strategies impact:

```text
MPP vs QS MSE
```

and understand the reasons behind any changes.

---

## Quantization Analysis

Use AIMET debugging and analysis tools to identify:

```text
Sensitive Layers

Error-Contributing Tensors

Quantization Bottlenecks
```

---

# AIMET Features Relevant To This Project

| Feature | Why It Matters |
|----------|---------------|
| QuantizationSimModel | Simulate quantization without deployment |
| Quantization Schemes | Compare TF, TF-Enhanced, Percentile |
| Activation Encodings | Understand activation quantization impact |
| QuantAnalyzer | Identify sensitive layers |
| AdaRound | Recover accuracy from quantized weights |
| CLE | Reduce quantization sensitivity |
| Bias Correction | Correct quantization-induced shifts |

---

# Key Takeaways

1. AIMET stands for **AI Model Efficiency Toolkit**.
2. AIMET is Qualcomm's framework for optimizing models prior to deployment.
3. Its primary purpose is to reduce the accuracy loss introduced by quantization.
4. Quantization Simulation (QuantSim) allows quantized behavior to be evaluated without device deployment.
5. AIMET provides multiple encoding strategies, analysis tools, and accuracy recovery techniques.
6. For NanoV4, AIMET will be used to study weight quantization, activation quantization, and quantization error analysis.
7. AIMET should be viewed as a **model optimization and quantization laboratory**, not merely a quantization library.

---

# Next Lesson

## Lesson 2: How Quantization Works in AIMET

Topics:

- Weights vs Activations
- What is an Encoding?
- Scale and Offset
- Symmetric vs Asymmetric Quantization
- Per-Tensor vs Per-Channel Quantization
- Quantization Error
- Why Different Quantization Schemes Exist
- Foundation for Understanding:
  - `post_training_tf`
  - `post_training_tf_enhanced`
  - `post_training_percentile`
