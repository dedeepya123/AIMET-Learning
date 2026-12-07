# AIMET Learning Repository

Goal:
Become comfortable with AIMET quantization,
debugging and analysis workflows.

Models:
- NanoV4 Text

Metrics:
- MSE between MPP and QS

Topics:
- Weight Quantization
- Activation Quantization
- QuantAnalyzer
- Layer Sensitivity
- Encoding Analysis

``` text
aimet-learning/
│
├── README.md
│
├── 01_quantization_fundamentals/
│   ├── weight_quantization.md
│   ├── activation_quantization.md
│   ├── symmetric_vs_asymmetric.md
│   └── per_tensor_vs_per_channel.md
│
├── 02_aimet_quant_schemes/
│   ├── post_training_tf.md
│   ├── post_training_tf_enhanced.md
│   └── percentile.md
│
├── 03_nano_v4_experiments/
│   ├── exp001_weight_quant_schemes.md
│   ├── exp002_activation_quant_schemes.md
│   └── results.csv
│
├── 04_quant_analyzer/
│   ├── setup.md
│   ├── layer_sensitivity.md
│   └── observations.md
│
└── 05_debugging_patterns/
    ├── mse_increase_checklist.md
    └── common_issues.md
