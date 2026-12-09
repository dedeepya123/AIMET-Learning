# Lesson 10: QuantAnalyzer - Finding Where Quantization Error Comes From

## Objective

Understand what QuantAnalyzer is, why it exists, how it fits into the AIMET workflow, and how it helps identify the true sources of quantization error in a model.

---

# Why Do We Need QuantAnalyzer?

After running our first quantization experiments, we can answer:

```text
How much error exists?
```

Example:

| Scheme | Logits MSE | Hidden MSE | PKV MSE |
|----------|-----------:|-----------:|---------:|
| TF | 13.80 | 6.62 | 0.0026 |
| TF Enhanced | 124.64 | 100.54 | 0.7725 |
| Percentile | ... | ... | ... |

This tells us:

```text
The quantized model differs from MPP.
```

However it does NOT tell us:

```text
Which layer caused the error?

Which quantizer is sensitive?

Is the problem in weights?

Is the problem in activations?

Which tensor should be fixed?
```

---

# The Problem We Faced Manually

Consider the work done during the TF, TF Enhanced, and Percentile experiments.

To understand the unexpectedly large MSE increase we had to:

```text
Dump quantizer encodings

Compare JSON files

Inspect scales

Inspect clipping ranges

Compare activation tensors

Analyze ScatterElements outputs
```

All of this required:

```text
Manual detective work
```

QuantAnalyzer automates that process.

---

# Mental Model

Think of QuantAnalyzer as:

```text
AIMET's Quantization Debugger
```

It systematically answers:

```text
What layer is hurting me?
```

instead of forcing the engineer to inspect thousands of quantizers manually.

---

# What QuantAnalyzer Actually Does

According to the AIMET implementation, QuantAnalyzer bundles five major analyses:

```text
1. Model Sensitivity To Quantization

2. Per-Layer Sensitivity Analysis

3. Per-Layer Encoding Export

4. Per-Layer Histogram Export

5. Per-Layer MSE Analysis
```

---

# Where It Fits In The Workflow

Our workflow so far:

```text
FP32 Model
          ↓
QuantSim
          ↓
TF / TF Enhanced / Percentile
          ↓
MPP vs QS MSE
```

QuantAnalyzer adds:

```text
FP32 Model
          ↓
QuantSim
          ↓
MPP vs QS MSE
          ↓
QuantAnalyzer
          ↓
Identify Root Cause
```

---

# Analysis #1: Model Sensitivity To Quantization

API:

```python
check_model_sensitivity_to_quantization(sim)
```

---

## What It Measures

AIMET evaluates:

### FP32 Baseline

```text
W32 A32
```

No quantization.

---

### Weight Quantization Only

```text
W8 A32
```

Weights quantized.

Activations remain floating point.

---

### Activation Quantization Only

```text
W32 A8
```

Activations quantized.

Weights remain floating point.

---

# Why This Is Useful

Suppose:

```text
Weight Quantization
```

causes:

```text
1% degradation
```

but:

```text
Activation Quantization
```

causes:

```text
20% degradation
```

Then immediately we know:

```text
Activation Quantization
is the real problem.
```

---

# Relevance To NanoV4

This directly supports the task:

```text
Parameter Quantization

vs

Activation Quantization
```

which were explicitly listed separately.

---

# Analysis #2: Per-Layer Sensitivity Analysis

QuantAnalyzer provides two complementary approaches.

---

## Option 1

```python
perform_per_layer_analysis_by_enabling_quant_wrappers()
```

---

### How It Works

Start with:

```text
Everything FP32
```

Then:

```text
Quantize One Layer
```

at a time.

---

Example

```text
Only Layer 1 Quantized
```

Measure:

```text
Output Score
```

---

Then:

```text
Only Layer 2 Quantized
```

Measure again.

---

Goal:

```text
Which layer causes
the biggest degradation
by itself?
```

---

## Option 2

```python
perform_per_layer_analysis_by_disabling_quant_wrappers()
```

---

### How It Works

Start with:

```text
Everything Quantized
```

which represents deployment.

Then:

```text
Disable Quantization
for One Layer
```

at a time.

---

Example:

```text
All Quantized

except q_proj
```

Measure.

---

Goal:

```text
Which layer contributes
the most error
inside the full quantized model?
```

---

# Why Option 2 Is Often More Useful

This reflects:

```text
Real Deployment Conditions
```

because all other quantization noise remains present.

---

# Connection To ScatterElements

During earlier experiments we manually discovered:

```text
ScatterElements
```

as a potentially problematic tensor.

QuantAnalyzer would automatically reveal:

```text
Is ScatterElements
actually the major error source?

Or is there another
even more sensitive tensor?
```

---

# Analysis #3: Export Encoding Ranges

API:

```python
export_per_layer_encoding_min_max_range()
```

---

## What It Produces

Information similar to our custom:

```python
dump_quantizer_state()
```

utility.

---

Exports:

```text
Encoding Min

Encoding Max

Weight Encodings

Activation Encodings
```

for every quantizer.

---

# Why This Is Useful

Allows direct visualization of:

```text
Large Ranges

Tiny Ranges

Clipping Behavior

Outlier Sensitivity
```

without manually parsing JSON.

---

# Analysis #4: Export Histograms

API:

```python
export_per_layer_stats_histogram()
```

---

## What It Produces

Histogram visualizations showing:

```text
Tensor Distributions
```

for activations and weights.

---

Example:

```text
Huge Spike Near Zero

Tiny Informative Tail
```

becomes immediately visible.

---

# Why This Is Important

This would have revealed our:

```text
ScatterElements
```

issue much earlier.

Instead of seeing:

```text
Encoding Numbers
```

we would directly observe:

```text
Sparse Distribution

Almost All Values ≈ 0

Small Important Tail
```

visually.

---

# Important Limitation

Histogram export only works for schemes that maintain histograms.

Examples:

```text
TF Enhanced

SQNR

Percentile
```

---

It does NOT work for:

```text
post_training_tf
```

because Min-Max stores only:

```text
Min

Max
```

and no histogram.

---

# Analysis #5: Per-Layer MSE Loss

API:

```python
export_per_layer_mse_loss()
```

---

## What It Measures

AIMET runs:

```text
FP32 Model
```

and

```text
Quantized Model
```

on the same data.

---

For every layer:

```text
Layer Output FP32

vs

Layer Output Quantized
```

---

Then computes:

```text
MSE
```

for that layer.

---

# Why This Is Extremely Valuable

Instead of:

```text
Overall Model MSE
```

you get:

```text
Layer 1 MSE

Layer 2 MSE

Layer 3 MSE

...
```

---

This directly answers:

```text
Where is quantization error being introduced?
```

---

# Why This Is The Best First QuantAnalyzer Experiment

Among all QuantAnalyzer features:

```text
Per-Layer MSE
```

requires the least new infrastructure.

---

Needs only:

```text
Representative Input Data
```

which we already have:

```python
build_calibration_dataloader(ctx)
```

---

No accuracy metric.

No labels.

No evaluation callback.

No perplexity computation.

---

# Why We Should NOT Use analyze()

QuantAnalyzer provides:

```python
analyze(...)
```

which runs everything automatically.

---

However:

```python
analyze()
```

creates a brand-new QuantSim internally.

---

Problem:

It ignores our custom NanoV4 setup:

```text
Mixed Precision

Frozen Quantizers

GG Pre-Quantized Weights

TF Enhanced Experiments

Percentile Experiments
```

---

Result:

```text
Analysis would be performed
on a different model
than the one we studied.
```

---

# Correct Approach

Instead of:

```python
analyze()
```

we should:

```python
Create QuantSim

Run Calibration

Apply Desired Scheme

Then Invoke Analysis APIs
Directly On That QuantSim
```

---

Example:

```python
qs = builder.create_qs_model(...)

apply_tf_enhanced_scheme(qs)

perform_calibration(...)

quant_analyzer.export_per_layer_mse_loss(qs)
```

---

# Inputs Required

Different analyses require different inputs.

---

## Sensitivity Analysis

Requires:

```python
eval_callback(model) -> float
```

Example:

```python
Negative Logits MSE
```

or

```python
Perplexity
```

---

## Per-Layer MSE

Requires:

```python
Dataset Iterator
```

Only.

This is already available.

---

## Encoding Export

Requires:

```text
Nothing Additional
```

---

## Histogram Export

Requires:

```text
Histogram-Based Analyzer
```

such as:

```text
TF Enhanced

Percentile
```

---

# Recommended Experiment Order

## QuantAnalyzer Experiment 1

```text
Per-Layer MSE Export
```

Goal:

```text
Find The Largest Error Contributors
```

---

## QuantAnalyzer Experiment 2

```text
Encoding Range Export
```

Goal:

```text
Understand Why Those Layers Fail
```

---

## QuantAnalyzer Experiment 3

```text
Histogram Export
```

Goal:

```text
Visualize Tensor Distributions
```

---

## QuantAnalyzer Experiment 4

```text
Sensitivity Analysis
```

Goal:

```text
Determine Whether
Weights Or Activations
Are The Primary Problem
```

---

# Connection To Future Experiments

QuantAnalyzer answers:

```text
Where is the problem?
```

---

Mixed Precision answers:

```text
Can we fix it
with more bits?
```

---

AdaRound answers:

```text
Can we fix it
with better weight rounding?
```

---

Activation Quantization Studies answer:

```text
Can we fix it
with different activation encodings?
```

---

# Key Takeaways

1. QuantAnalyzer is AIMET's built-in quantization debugging framework.
2. It automates the manual investigation process we performed during TF, TF Enhanced, and Percentile experiments.
3. It can isolate the contribution of weight quantization and activation quantization separately.
4. It can identify quantization-sensitive layers.
5. It can export per-layer encoding information.
6. It can export activation and weight histograms.
7. It can compute per-layer MSE between FP32 and quantized outputs.
8. Per-layer MSE analysis is the easiest and most useful starting point for NanoV4 investigations.
9. QuantAnalyzer should operate on our existing QuantSim object, not on a newly-created generic QuantSim.
10. QuantAnalyzer is the natural next step after quantization scheme experiments because it explains where the observed MSE is coming from.
