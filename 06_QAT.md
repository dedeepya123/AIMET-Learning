# Lesson 6: Quantization Aware Training (QAT)

## Objective

Understand what Quantization Aware Training (QAT) is, why it is used, how it differs from PTQ, and when it should be applied.

---

# The Problem PTQ Can't Always Solve

In Post Training Quantization (PTQ), we:

```text
Train FP32 Model
      ↓
Insert Quantizers
      ↓
Compute Encodings
      ↓
Evaluate
```

The model weights remain unchanged.

We only determine:

```text
Min
Max
Scale
Offset
```

for quantization.

---

Suppose we have a model:

```text
FP32 Accuracy = 90%
```

After PTQ:

```text
INT8 Accuracy = 78%
```

This is a large drop.

Why?

Because the network was trained assuming:

```text
Perfect FP32 Computation
```

but during deployment it experiences:

```text
Quantization Noise
```

The model never learned how to handle this noise.

---

# What Is QAT?

Quantization Aware Training (QAT) addresses this problem.

Instead of:

```text
Train
     ↓
Quantize
```

we perform:

```text
Train
     ↓
Insert Quantizers
     ↓
Continue Training
     ↓
Deploy
```

The model sees quantization noise during training.

As a result, it learns parameters that are more robust to quantization.

---

# Mental Model

PTQ says:

```text
Let's quantize the trained model.
```

QAT says:

```text
Let's allow the model to adapt
to quantization.
```

---

# Why QAT Works

Recall QuantSim.

Every forward pass contains:

```text
Tensor
 ↓
Quantize
 ↓
Dequantize
 ↓
Approximate Tensor
```

Example:

Original:

```text
0.237
```

After Quantization:

```text
0.240
```

The network now sees:

```text
0.240
```

instead of:

```text
0.237
```

during training.

Over many iterations, weights adjust themselves to compensate for this error.

---

# PTQ vs QAT

## PTQ

```text
FP32 Model
      ↓
Compute Encodings
      ↓
Quantize
      ↓
Deploy
```

Characteristics:

✅ Fast

✅ No retraining

✅ No labels required

✅ Low cost

❌ May lose accuracy

---

## QAT

```text
FP32 Model
      ↓
Compute Encodings
      ↓
Insert Quantizers
      ↓
Train With Quantization Noise
      ↓
Deploy
```

Characteristics:

✅ Better accuracy

✅ Learns around quantization noise

❌ Requires training

❌ Requires labels

❌ Requires compute resources

❌ Requires hyperparameter tuning

---

# Important Insight

QAT is not a replacement for PTQ.

QAT starts from PTQ.

Workflow:

```text
PTQ
 ↓
Evaluate
 ↓
Accuracy Good?
     ↓
     Yes → Stop
     ↓
     No
     ↓
QAT
```

---

# Why PTQ Comes First

Suppose:

```text
FP32 Accuracy = 90%

PTQ Accuracy = 89%
```

There is no reason to run QAT.

The gain would likely be negligible.

QAT is used when:

```text
Quantization Loss
```

is significant.

---

# What Actually Learns During QAT?

This is where many people get confused.

During PTQ:

```text
Weights Fixed
Encodings Fixed
```

---

During QAT:

```text
Weights Learnable
```

and depending on the QAT variant:

```text
Encodings May Also Be Learnable
```

---

# Two Variants of QAT

---

# Variant 1: QAT Without Range Learning

## What Learns?

```text
Weights
```

Only.

---

## What Stays Fixed?

```text
Min
Max
Scale
Offset
```

remain fixed.

These values come from PTQ calibration.

---

Workflow:

```text
PTQ Calibration
      ↓
Compute Encodings
      ↓
Freeze Encodings
      ↓
Train Weights
```

---

## Advantages

✅ Lower memory

✅ Simpler

✅ Stable convergence

✅ Most commonly used

---

# Variant 2: QAT With Range Learning

## What Learns?

```text
Weights
Min
Max
Scale
Offset
```

All become trainable.

---

Instead of:

```text
Min = -8

Max = 8
```

remaining fixed,

training might update them to:

```text
Min = -6.7

Max = 7.2
```

if that improves accuracy.

---

## Advantages

✅ Potentially lower quantization error

✅ Better quantization ranges

---

## Disadvantages

❌ Much higher memory usage

❌ More difficult training

❌ Longer runtime

---

# Why Range Learning Helps

Remember:

```text
Encoding Quality
```

determines:

```text
Quantization Noise
```

PTQ selects a good encoding.

QAT with range learning attempts to find an even better encoding using gradient descent.

---

# AIMET Recommendation

Most workflows use:

```text
PTQ
         ↓
QAT Without Range Learning
```

first.

Range learning is used only when additional gains are needed.

---

# Recommended Workflow

According to AIMET:

```text
FP32 Model
       ↓
PTQ
       ↓
Evaluate
       ↓
QAT
       ↓
Evaluate
       ↓
Deploy
```

---

# Recommendation 1: Use PTQ First

AIMET recommends:

```text
Sequential MSE

TF Enhanced

Other PTQ Improvements
```

before QAT.

Reason:

QAT is a fine-tuning step.

If PTQ accuracy is already very poor:

```text
QAT Often Struggles
```

because the starting point is weak.

---

# Recommendation 2: Use Small Learning Rate

QAT is:

```text
Fine Tuning
```

not full retraining.

Example:

```text
1e-5

1e-6
```

often works better than large learning rates.

Why?

Because quantized networks are sensitive to parameter changes.

Large updates can destabilize training.

---

# Recommendation 3: Apply QAT Selectively

This is extremely important.

Many engineers do:

```text
All Layers → QAT
```

AIMET recommends:

```text
Sensitive Layers → QAT
```

instead.

---

# Why?

Suppose:

```text
Layer A
```

already quantizes well.

QAT may actually move it away from its optimal quantized state.

Meanwhile:

```text
Layer B
```

may be responsible for most quantization error.

Focus training there.

---

# Relationship With QuantAnalyzer

QuantAnalyzer helps identify:

```text
Most Sensitive Layers
```

Example:

```text
Attention Projection

MLP Projection

Output Layer
```

These layers become candidates for:

```text
Mixed Precision
QAT
```

---

# QAT Workflow Inside AIMET

---

## Step 1

Create QuantSim.

```python
sim = QuantizationSimModel(...)
```

---

## Step 2

Run PTQ calibration.

```python
sim.compute_encodings(...)
```

Now encodings exist.

---

## Step 3

Evaluate quantized model.

```text
PTQ Accuracy
```

---

## Step 4

Continue training.

```python
optimizer = torch.optim.SGD(
    sim.model.parameters(),
    lr=1e-5
)
```

Notice:

```text
sim.model
```

is trained.

Not the original model.

---

## Step 5

Forward passes now include:

```text
Quantize
 ↓
Dequantize
 ↓
Compute Loss
 ↓
Backpropagation
```

The model learns under quantization conditions.

---

## Step 6

Evaluate again.

Example:

```text
PTQ Accuracy = 68.0%

QAT Accuracy = 70.8%
```

This is exactly the example shown in the documentation.

---

# PTQ vs QAT: Intuition

Imagine teaching someone to walk.

---

PTQ:

```text
Train Normally
     ↓
Give Heavy Backpack
     ↓
Walk
```

The person was not trained for the extra weight.

---

QAT:

```text
Give Backpack
     ↓
Train Walking
     ↓
Adapt
     ↓
Walk Better
```

The person learns how to compensate.

Quantization noise is the backpack.

---

# Where QAT Fits In AIMET Workflow

```text
FP32 Model
      ↓
QuantSim
      ↓
PTQ Calibration
      ↓
Evaluate
      ↓
Accuracy Good?
      ├── Yes → Export
      │
      └── No
            ↓
           QAT
            ↓
       Re-Evaluate
            ↓
          Export
```

---

# Relevance To NanoV4

For the current NanoV4 task:

```text
Parameter Quantization Schemes

Activation Quantization

QuantAnalyzer
```

are much earlier stages of the AIMET workflow.

QAT is not currently the primary focus.

However, understanding QAT is important because it represents:

```text
The final accuracy-recovery stage
when PTQ techniques are insufficient.
```

---

# Key Takeaways

1. QAT stands for Quantization Aware Training.
2. QAT fine-tunes the model while quantization noise is present.
3. QAT usually starts from a PTQ-calibrated model.
4. PTQ computes encodings, while QAT adapts the model to those encodings.
5. QAT generally provides better accuracy than PTQ alone.
6. QAT requires training data, compute resources, and hyperparameter tuning.
7. In QAT without range learning, only weights are trained.
8. In QAT with range learning, both weights and quantization ranges become trainable.
9. Small learning rates are generally recommended.
10. QAT should ideally be applied only to quantization-sensitive layers identified through analysis tools such as QuantAnalyzer.
