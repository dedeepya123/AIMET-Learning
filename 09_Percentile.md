# Lesson 9: Understanding `PercentileEncodingAnalyzer`

## Objective

Understand how percentile-based quantization works, how it differs from TF and TF Enhanced, and what kinds of distributions benefit from percentile clipping.

---

# Why Do We Need Percentile Quantization?

Recall:

## TF (Min-Max)

```text
Keep Everything
```

Example:

```text
[-100, 100]
```

Encoding becomes:

```text
[-100, 100]
```

No clipping.

Problem:

```text
A few outliers can dominate the range.
```

---

## TF Enhanced (SQNR)

```text
Try Many Candidate Ranges
```

and choose:

```text
Range With Lowest Estimated Error
```

Problem:

```text
More complicated

Optimization based

Can behave unexpectedly
```

---

# Core Idea Of Percentile Quantization

Percentile quantization asks:

```text
What if I simply ignore
the most extreme values?
```

Instead of:

```text
Optimize Error
```

it does:

```text
Clip A Fixed Percentage
```

of the distribution.

---

# How It Works

During calibration AIMET builds:

```text
Histogram
```

for each tensor.

Typically:

```text
2048 bins
```

---

Example Distribution

```text
Most Values

[-5, 5]

Few Outliers

[-100, 100]
```

---

If:

```text
Percentile = 99%
```

then:

```text
Top 0.5% Values

Bottom 0.5% Values
```

are discarded.

---

Encoding becomes:

```text
[-5, 5]
```

instead of:

```text
[-100, 100]
```

---

# Important Difference From TF Enhanced

TF Enhanced asks:

```text
Which Range Produces
Lowest Estimated Error?
```

---

Percentile asks:

```text
Keep N%

Discard Remaining %
```

No optimization.

No search.

No candidate evaluation.

---

# Statistics Collected

Like TF Enhanced:

```text
Histogram
```

is collected.

Unlike TF:

```text
Min

Max
```

alone are not sufficient.

---

# Choosing Min And Max

Example:

```text
Percentile = 99
```

means:

```text
Discard Lowest 0.5%

Discard Highest 0.5%
```

Then:

```text
Remaining Range
```

becomes:

```text
Encoding Range
```

---

# Percentile = 100

This is an important special case.

```text
Percentile = 100
```

means:

```text
Discard Nothing
```

---

Result:

```text
Essentially Equivalent To TF
```

except for small histogram discretization differences.

---

# Why Percentile Is Attractive

The behavior is predictable.

Example:

```text
Percentile = 99.9
```

always means:

```text
Ignore Top 0.05%

Ignore Bottom 0.05%
```

Nothing more.

Nothing less.

---

# Advantages

## Simple

No costly search.

---

## Deterministic

Same histogram.

Same result.

---

## Easy To Reason About

A clipping amount is explicitly specified.

---

## Handles True Outliers Well

Example:

```text
9999 values between -5 and 5

1 value at 100
```

Percentile naturally removes the outlier.

---

# Disadvantages

## Rare Does Not Mean Unimportant

This is critical.

Percentile only knows:

```text
Frequency
```

not

```text
Importance
```

---

Example:

```text
99.9% Values

Near Zero
```

and

```text
0.1% Values

Contain Critical Information
```

Percentile may discard exactly the information you care about.

---

# Example: KV Cache Problem

Example tensor:

```text
Mostly Zeros
```

with:

```text
Small Non-Zero Tail
```

containing important values.

---

Percentile sees:

```text
Rare Values
```

and decides:

```text
Clip Them
```

because it has no semantic understanding.

---

Result:

```text
Large Accuracy Degradation
```

despite clipping only a tiny percentage.

---

# Comparison Against Other Schemes

| Scheme | Strategy |
|----------|----------|
| TF | Keep Entire Range |
| TF Enhanced | Minimize Estimated Quantization Error |
| Percentile | Keep Fixed Percentage Of Distribution |

---

# Expected Behavior In NanoV4

Potential benefit:

```text
Attention Outliers

Hidden State Outliers

Rare Extreme Activations
```

may be handled more gracefully than Min-Max.

---

Potential risk:

```text
KV Cache Tensors

Sparse Information

Rare Important Activations
```

may be clipped.

---

# Recommended Experiments

## Experiment A

Percentile:

```text
100%
```

Expected:

```text
Nearly Identical To TF
```

Purpose:

```text
Sanity Check
```

---

## Experiment B

Percentile:

```text
99.9%
```

Expected:

```text
Some Clipping
```

Purpose:

```text
Measure Tradeoff Between
Clipping And Quantization Error
```

---

# What To Record

For every experiment:

```text
MPP vs QuantSim MSE
```

---

Additionally:

```text
Encoding Min

Encoding Max

Scale

Offset
```

---

And:

```text
Percentile Value
```

used.

---

# Key Takeaways

1. Percentile quantization uses histogram statistics.
2. It clips a fixed percentage of values from both tails.
3. It does not perform optimization like TF Enhanced.
4. Percentile = 100 is approximately equivalent to TF.
5. Lower percentiles increase clipping.
6. It works well when outliers are truly unimportant.
7. It performs poorly when rare values contain important information.
8. Its behavior is easier to reason about than TF Enhanced.
9. It is computationally cheaper than SQNR-based approaches.
10. The primary experiment is understanding whether clipping improves or worsens MPP vs QuantSim MSE for NanoV4.
