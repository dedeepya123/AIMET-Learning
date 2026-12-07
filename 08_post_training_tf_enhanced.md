# Lesson 8: Understanding `post_training_tf_enhanced` (SQNR-Based Quantization)

## Objective

Understand how `QuantScheme.post_training_tf_enhanced` works internally, how it differs from Min-Max quantization, and why it often produces lower quantization error.

---

# Why Do We Need TF Enhanced?

Recall the behavior of:

```text
post_training_tf
```

During calibration it tracks:

```text
Running Min

Running Max
```

and uses the full observed range.

Example:

```text
Observed Values

[-100, 5]
```

Encoding:

```text
[-100, 5]
```

Even if:

```text
99.9% of values
```

are actually within:

```text
[-5, 5]
```

the outlier still determines the range.

This increases quantization error for the majority of tensor values.

---

# Core Idea

Instead of asking:

```text
What is the largest range observed?
```

TF Enhanced asks:

```text
What encoding produces
the lowest overall quantization error?
```

This is a fundamentally different objective.

---

# Mental Model

### TF

```text
Observe Min
Observe Max

Use Them Directly
```

---

### TF Enhanced

```text
Observe Distribution
       ↓
Build Histogram
       ↓
Try Many Candidate Encodings
       ↓
Estimate Quantization Error
       ↓
Choose Best Encoding
```

---

# Statistics Collected

Unlike Min-Max:

```text
Min

Max
```

TF Enhanced collects a:

```text
Histogram
```

for every quantizer.

AIMET uses:

```text
512 Bins
```

per tensor.

---

Example

Suppose activation values are:

```text
0
1
2
3
4
5
100
```

TF only remembers:

```text
Min = 0

Max = 100
```

---

TF Enhanced remembers:

```text
Most values near 0-5

Few values near 100
```

because it stores the distribution.

---

# Histogram Window Behavior

One very important AIMET implementation detail:

The histogram range is determined largely by:

```text
The First Calibration Batch
```

AIMET establishes an initial window and allows it to grow only up to:

```text
3x
```

the original range.

---

Example

Batch 1:

```text
[-10, 10]
```

Histogram window:

```text
[-30, 30]
```

maximum.

---

Later Batch:

```text
[-100, 100]
```

Values outside:

```text
[-30, 30]
```

are clipped into edge bins.

The histogram does not continue expanding indefinitely.

---

# Why This Matters

Unlike Min-Max:

```text
Outliers appearing late
```

may not strongly affect TF Enhanced.

This is often beneficial.

However:

```text
Bad First Batch
```

can cause issues.

---

# Core Optimization Goal

TF Enhanced is based on:

```text
SQNR
```

or

```text
Signal-to-Quantization-Noise Ratio
```

optimization.

Internally the implementation minimizes something very close to:

```text
Mean Squared Error (MSE)
```

between:

```text
Original Tensor
```

and

```text
Quantized-Dequantized Tensor
```

---

# What Is Being Optimized?

Conceptually AIMET repeatedly asks:

```text
If I choose this encoding:

How much error will quantization create?
```

---

Example:

Candidate A

```text
[-100, 100]
```

No clipping.

Large rounding error.

---

Candidate B

```text
[-10, 10]
```

Some clipping.

Much better resolution.

---

Candidate C

```text
[-15, 15]
```

Moderate clipping.

Moderate resolution.

---

AIMET evaluates all candidates and picks the one with:

```text
Lowest Estimated Error
```

---

# Candidate Search

TF Enhanced does not use only one encoding.

It evaluates multiple possibilities.

For each candidate:

```text
Scale

Offset
```

are derived.

The tensor distribution is then:

```text
Quantized

Dequantized

Error Estimated
```

using the histogram.

---

The encoding with the smallest total error wins.

---

# Error Model

TF Enhanced estimates:

```text
Quantization Error
```

using:

```text
L2 Error
```

or

```text
Squared Error
```

which is very similar to:

```text
MSE
```

the metric used in many quantization experiments.

---

# Why It Usually Performs Better

Consider:

```text
10000 values between -5 and 5

5 values at 100
```

---

Min-Max:

```text
Encoding

[-100,100]
```

Most quantization levels are wasted.

---

TF Enhanced:

```text
Encoding

[-8,8]
```

might be selected.

The outliers get clipped.

The majority of values get much better precision.

Total error becomes lower.

---

# Key Tradeoff

TF:

```text
No Clipping

Potentially Huge Rounding Error
```

---

TF Enhanced:

```text
Some Clipping

Less Rounding Error
```

The algorithm balances these two effects.

---

# Advantages

## Distribution Aware

Uses histogram information.

---

## Explicitly Minimizes Quantization Error

Closest to actual reconstruction error.

---

## Better Outlier Handling

Outliers do not automatically dictate encoding range.

---

## Usually Lower MSE

Especially for:

```text
Transformers

LLMs

Attention Activations
```

where extreme values occur.

---

# Disadvantages

## More Expensive

Requires:

```text
Histogram Construction

Candidate Evaluation

Error Estimation
```

for every quantizer.

---

## Sensitive To Calibration Order

The histogram expansion window is based on the first batch.

A non-representative first batch can hurt results.

---

## Less Transparent

With Min-Max:

```text
I know exactly why
the encoding is chosen.
```

With TF Enhanced:

```text
Encoding is the result
of an optimization process.
```

---

# Failure Modes

## Narrow First Calibration Batch

Example:

First prompt:

```text
"What is the capital of France?"
```

Very small activation range.

---

Much later:

```text
Long reasoning prompt
```

Much larger activation range.

---

Because the histogram window was established early:

```text
Large later activations
```

may be partially clipped.

---

## Calibration Dataset Not Representative

If calibration data does not reflect actual usage:

```text
Error Estimates
```

become misleading.

---

# What To Record During Experiments

Everything recorded for TF:

```text
Observed Min

Observed Max

Encoding Min

Encoding Max

Scale

Offset

Bitwidth
```

plus:

---

## Histogram Range

```text
Histogram Window
```

---

## Range Compression

Compare:

```text
Observed Range
```

vs

```text
Chosen Encoding Range
```

Example:

```text
Observed

[-100,100]
```

Chosen:

```text
[-15,15]
```

This directly shows where clipping was introduced.

---

## MPP vs QuantSim MSE

Most important metric.

---

## Per-Layer MSE

Useful when comparing against:

```text
post_training_tf
```

later.

---

# Comparing TF And TF Enhanced

| Feature | TF | TF Enhanced |
|----------|-----------|-------------|
| Statistics | Min/Max | Histogram |
| Outlier Handling | Poor | Better |
| Optimization | None | Error Minimization |
| Clipping Allowed | No | Yes |
| Calibration Cost | Low | Higher |
| Explainability | Very High | Moderate |
| Expected MSE | Higher | Lower |

---

# Expected Behavior On NanoV4

For:

```text
Attention Outputs

Hidden States

Logit-Adjacent Activations
```

TF Enhanced often performs better because:

```text
Outliers explain very little
of the actual tensor mass.
```

The encoding can focus on where most values occur.

---

However:

```text
Calibration Prompt Ordering
```

may matter because of the histogram growth limitation.

A useful experiment is:

```text
Run identical calibration data

Change only prompt order

Compare MSE
```

to determine whether this behavior affects NanoV4.

---

# Mental Model

Think of TF Enhanced as:

```text
Collect Tensor Distribution
         ↓
Build Histogram
         ↓
Try Many Encodings
         ↓
Estimate Quantization Error
         ↓
Choose Encoding With Lowest Error
```

while Min-Max simply does:

```text
Find Smallest Value

Find Largest Value

Use Them
```

---

# Key Takeaways

1. `post_training_tf_enhanced` is an SQNR/MSE-based quantization scheme.
2. It builds a 512-bin histogram rather than storing only min/max.
3. It searches multiple candidate encodings and selects the one with the lowest estimated quantization error.
4. It explicitly balances clipping error against rounding error.
5. It usually handles outliers better than Min-Max quantization.
6. It often produces lower MPP vs QuantSim MSE than `post_training_tf`.
7. Histogram growth is limited, making calibration order more important than in Min-Max quantization.
8. The chosen encoding range is often smaller than the full observed range.
9. TF Enhanced is best viewed as an optimization-based encoding selection strategy.
10. The goal is not to preserve every value, but to minimize total quantization error.
