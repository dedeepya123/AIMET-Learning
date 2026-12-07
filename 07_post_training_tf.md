# Lesson 7: Understanding `post_training_tf` (Min-Max Quantization)

## Objective

Understand exactly how `QuantScheme.post_training_tf` works internally in AIMET v2, how encodings are computed, and why this scheme is often used as the baseline quantization technique.

---

# Why Learn `post_training_tf`?

For NanoV4 quantization experiments, `post_training_tf` is the current baseline quantization scheme used in the pipeline.

Understanding it helps answer:

```text
Why was a particular encoding selected?

Why did MPP and QuantSim differ?

When does Min-Max quantization work well?

When does Min-Max quantization fail?
```

---

# High-Level Idea

`post_training_tf` is simply a:

```text
Min-Max Observer
```

During calibration it tracks:

```text
Running Minimum

Running Maximum
```

for every quantizer.

It does NOT:

```text
Build Histograms

Reject Outliers

Optimize For MSE

Search For Better Ranges
```

It simply remembers:

```text
Smallest Value Ever Seen

Largest Value Ever Seen
```

during calibration.

---

# What Statistics Are Collected?

Unlike more advanced schemes:

```text
TF Enhanced

Percentile
```

which collect histogram information,

`post_training_tf` stores only:

```text
Observed Min

Observed Max
```

for each tensor.

---

Example:

### Batch 1

```text
[-4, 3]
```

Current range:

```text
Min = -4

Max = 3
```

---

### Batch 2

```text
[-6, 2]
```

Updated range:

```text
Min = -6

Max = 3
```

---

### Batch 3

```text
[-2, 8]
```

Updated range:

```text
Min = -6

Max = 8
```

---

Final encoding range becomes:

```text
[-6, 8]
```

---

# Internal Update Rule

Conceptually:

```python
running_min = min(running_min, batch_min)

running_max = max(running_max, batch_max)
```

Therefore:

```text
Observed Range
```

can only:

```text
Stay The Same

or

Grow Larger
```

during calibration.

It never shrinks.

---

# Important Consequence

A single outlier can permanently affect the final encoding.

Example:

```text
Batch 1 : [-4, 4]

Batch 2 : [-5, 5]

Batch 3 : [-100, 5]
```

Final encoding:

```text
[-100, 5]
```

even though most values were in:

```text
[-5, 5]
```

This is the biggest weakness of Min-Max quantization.

---

# Zero Is Always Included

AIMET forces:

```text
0
```

to be representable.

Internally:

```python
min_with_zero = min(observed_min, 0)

max_with_zero = max(observed_max, 0)
```

---

Example 1

Observed:

```text
[2, 8]
```

Encoding becomes:

```text
[0, 8]
```

---

Example 2

Observed:

```text
[-10, -2]
```

Encoding becomes:

```text
[-10, 0]
```

---

# Why Must Zero Be Representable?

Many neural network operations rely on an exact representation of:

```text
0
```

Examples:

```text
Padding

ReLU

Masking

Fixed-Point Hardware Kernels
```

Therefore AIMET always guarantees:

```text
0 ∈ Encoding Range
```

---

# Symmetric vs Asymmetric Quantization

Activations and weights are typically quantized differently.

---

## Activations

Usually:

```text
Per-Tensor

Asymmetric
```

Example:

```text
qmin = 0

qmax = 255
```

The observed floating-point range maps directly to:

```text
[0,255]
```

---

## Weights

Usually:

```text
Per-Channel

Symmetric
```

AIMET forces a range centered around zero.

---

Example

Observed:

```text
Min = -0.1

Max = 0.3
```

Encoding becomes:

```text
[-0.3, 0.3]
```

instead of:

```text
[-0.1, 0.3]
```

---

# Symmetric Quantization Inefficiency

Consider:

```text
Min = -0.05

Max = 2.0
```

Symmetric quantization creates:

```text
[-2.0, 2.0]
```

Now the region:

```text
[-2.0, -0.05]
```

contains almost no values.

Many quantization levels are essentially wasted.

This phenomenon is called:

```text
Symmetric Quantization Inefficiency
```

and is a common source of quantization error.

---

# Computing Scale And Offset

Once:

```text
Min

Max
```

are known,

AIMET computes:

```text
Scale (Delta)

Offset (Zero Point)
```

mathematically.

Conceptually:

```text
Scale

=
Float Range
/
Integer Range
```

---

Example

```text
Float Range

[-8, 8]

INT8 Range

[-128, 127]
```

Scale determines:

```text
How Much One Quantization Step Represents
```

---

# Advantages Of `post_training_tf`

## Simple

Only two values are tracked:

```text
Min

Max
```

---

## Fast

Memory usage is:

```text
O(1)
```

per tensor.

---

## Easy To Debug

Every encoding can be explained using:

```text
Observed Min

Observed Max
```

---

## Scales To Large Models

Works efficiently for:

```text
Transformer Models

LLMs

Multi-Billion Parameter Networks
```

---

# Weaknesses Of `post_training_tf`

## Outlier Sensitivity

A single extreme value can dominate the encoding range.

Example:

```text
999 values near 0

1 value at 100
```

Encoding becomes:

```text
[-100,100]
```

even though most values are much smaller.

---

## Long-Tailed Distributions

Common in:

```text
Attention Logits

Transformer Activations

Pre-Softmax Outputs
```

These often quantize poorly under pure Min-Max.

---

## Skewed Weight Distributions

Example:

```text
Min = -0.05

Max = 2.0
```

Many quantization levels are wasted due to symmetric quantization.

---

## Multi-Modal Distributions

Example:

```text
Cluster Near -5

Cluster Near +5
```

with very few values in between.

Min-Max cannot distinguish this from a uniform distribution.

---

# What To Record During Experiments

For every layer or quantizer:

---

## Range Statistics

```text
Observed Min

Observed Max
```

---

## Final Encoding

```text
Encoding Min

Encoding Max
```

---

## Quantizer Configuration

```text
Bitwidth

Symmetric / Asymmetric

Per-Tensor / Per-Channel
```

---

## Quantization Parameters

```text
Scale

Offset
```

---

## Calibration Details

```text
Number Of Calibration Samples

Number Of Calibration Batches
```

---

## Accuracy Metrics

```text
MPP vs QuantSim MSE
```

---

## Layer-Level Metrics

```text
Per-Layer MSE
```

This becomes extremely useful later when comparing:

```text
TF

TF Enhanced

Percentile
```

---

# Expected Behavior In NanoV4

For well-behaved tensors:

```text
post_training_tf
```

should perform reasonably well.

For tensors containing:

```text
Outliers

Attention Spikes

Highly Skewed Distributions
```

expect:

```text
Higher MPP vs QuantSim MSE
```

because Min-Max allocates quantization levels according to extreme values rather than where most values actually occur.

---

# Mental Model

Think of `post_training_tf` as:

```text
Calibration Data
        ↓
Find Smallest Value Ever Seen
        ↓
Find Largest Value Ever Seen
        ↓
Use Those As Encoding Bounds
        ↓
Compute Scale And Offset
        ↓
Quantize Tensor
```

It is the simplest possible quantization scheme and serves as the baseline against which more advanced schemes are compared.

---

# Key Takeaways

1. `post_training_tf` is a Min-Max quantization scheme.
2. It tracks only running minimum and maximum values during calibration.
3. Zero is always forced into the encoding range.
4. Activations are typically asymmetric; weights are typically symmetric.
5. Symmetric quantization can waste resolution when distributions are skewed.
6. Min-Max is fast, simple, and easy to debug.
7. The biggest weakness is sensitivity to outliers.
8. A single calibration outlier can permanently expand the encoding range.
9. Min-Max often serves as the baseline quantization scheme.
10. MPP vs QuantSim MSE should always be analyzed together with encoding statistics to fully understand quantization behavior.
