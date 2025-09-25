# ML Performance Prediction Framework

A comprehensive machine learning framework for predicting performance degradation in multi-core systems under interference scenarios. This project demonstrates how performance monitoring counters (PMCs) and historical data can be used to predict performance impact when applications run concurrently on shared resources.

## 🎯 Project Overview

This framework addresses a critical challenge in modern computing: **predicting how application performance will degrade when multiple programs compete for shared system resources**. It provides two complementary approaches:

### 1. **ML-Predict**: Cross-Scenario Performance Prediction
Predicts performance degradation across different interference scenarios using scenario-level aggregated features.

### 2. **ML-Forecast**: Time-Series Performance Forecasting  
Forecasts future performance values within specific scenarios using time-series analysis of performance monitoring events.

## 🔬 Proof of Concept

This framework proves that **machine learning can effectively predict performance degradation in multi-core systems** by:

1. **Learning from Hardware Performance Counters**: Utilizing low-level system metrics (cache misses, branch mispredictions, memory accesses, etc.) to understand performance patterns
2. **Cross-Scenario Generalization**: Training on known interference patterns to predict performance in unseen scenarios
3. **Time-Series Forecasting**: Predicting future performance trends within ongoing executions
4. **Multi-Benchmark Validation**: Demonstrating effectiveness across different workload types (susanc, qsort, basicmath)

## 📊 Key Results

Based on the generated plots in the `plots/` directory, our models achieve:

- **Strong predictive accuracy** across multiple ensemble methods (Random Forest, Gradient Boosting, AdaBoost, etc.)
- **Consistent performance** across different interference scenarios (interf_cc_2_6, interf_cc_3_5, interf_cc_4_4, etc.)
- **Robust generalization** with low variance across multiple random runs
- **Effective learning curves** showing convergence with reasonable training data sizes

![Model Performance Overview](plots/RandomForestR_summary.png)
*Example: Random Forest Regressor showing strong performance across scenarios*

## 🏗️ Framework Architecture

```
ML-perf_prediction/
├── ML-predict/          # Cross-scenario prediction module
│   ├── classifier.py    # Ensemble regression models
│   ├── run_classifier.py # Main prediction pipeline
│   ├── config.yaml      # Prediction configuration
│   └── dataset/         # Data processing utilities
├── ML-forecast/         # Time-series forecasting module
│   ├── forecastTrainer.py # Time-series models (SVR, KernelRidge)
│   ├── run_forecast.py   # Main forecasting pipeline
│   ├── config.yaml       # Forecasting configuration
│   └── dataset/          # Shared data processing
└── plots/               # Generated performance visualizations
```

## 🚀 Quick Start

### Prerequisites
```bash
# Create and activate virtual environment
python3 -m venv proj_venv
source proj_venv/bin/activate

# Install dependencies
pip install numpy pandas scikit-learn matplotlib pyyaml
```

### Running Cross-Scenario Prediction
```bash
cd ML-predict
python run_classifier.py
```

### Running Time-Series Forecasting
```bash
cd ML-forecast
python run_forecast.py
```

## 📈 Data Flow and Methodology

### Input Data Structure
The framework processes performance monitoring data organized by:
- **Benchmarks**: Different applications (susanc, qsort, basicmath)
- **Scenarios**: Various interference patterns (solo, interf, interf_cc_X_Y)
- **Events**: Hardware performance counters (cache misses, branch predictions, memory accesses)

### Feature Engineering
The system creates rich feature sets including:
- **Baseline Features**: Raw performance counter values from solo execution
- **Interference Features**: Concurrent execution performance counters
- **Temporal Features**: Rolling averages, differences, and trends
- **Interaction Features**: Cross-correlations between different performance events
- **Competition Metrics**: Ratios and relative performance indicators

### Model Pipeline
1. **Data Preprocessing**: Normalization, feature selection, and validation splits
2. **Feature Engineering**: Advanced temporal and interaction features
3. **Model Training**: Ensemble of regression models with cross-validation
4. **Evaluation**: Multiple metrics (MAE, R², MSE) across scenarios and random seeds
5. **Visualization**: Comprehensive performance plots and learning curves

## 🧪 Experimental Setup

### Interference Scenarios
The framework evaluates performance under various co-location patterns:
- `solo`: Baseline single-application execution
- `interf`: General interference scenario
- `interf_cc_X_Y`: Specific core configurations (X cores for main app, Y for interfering apps)

### Benchmark Applications
- **susanc**: Corner detection algorithm (high computational intensity)
- **qsort**: Sorting algorithm (memory-intensive with irregular access patterns)  
- **basicmath**: Mathematical computations (balanced CPU and memory usage)

### Performance Metrics
- **Expected Performance Ratios**: Predefined performance degradation targets
- **MAE (Mean Absolute Error)**: Average prediction accuracy
- **R² Score**: Coefficient of determination for model fit quality
- **Cross-Scenario Validation**: Train on some scenarios, test on others

## 📊 Model Performance Analysis

### Ensemble Models Evaluated
1. **Random Forest Regressor**: Robust tree ensemble with feature importance
2. **Gradient Boosting Regressor**: Sequential weak learner improvement
3. **AdaBoost Regressor**: Adaptive boosting with error correction
4. **Extra Trees Regressor**: Extremely randomized trees for variance reduction
5. **Histogram Gradient Boosting**: Efficient gradient boosting implementation
6. **Voting Regressor**: Simple ensemble averaging
7. **Stacking Regressor**: Meta-learning ensemble combination

### Key Findings
- **Tree-based models** consistently outperform linear approaches for this problem
- **Ensemble methods** provide robust predictions across diverse interference patterns
- **Feature engineering** significantly improves prediction accuracy
- **Cross-scenario generalization** is achievable with sufficient training diversity

## 🔧 Configuration

### ML-Predict Configuration (`ML-predict/config.yaml`)
```yaml
dataset:
  training: true
  window_short: 5       # Short-term moving average window
  window_long: 25       # Long-term trend analysis window  
  target: absolute      # Prediction target type
  input_dirs: [...]     # Data source directories

classifier:
  models: 'all'         # Model selection ('all', 'fast', 'trees', or specific)
  training_rounds: 5    # Training iterations
  randomness_repeats: 5 # Stability evaluation runs
```

### ML-Forecast Configuration (`ML-forecast/config.yaml`)
```yaml
dataset:
  events: [...]         # Selected performance events for forecasting
  train_scenarios: [...] # Scenarios used for model training
```

## 🎯 Use Cases and Applications

1. **Data Center Resource Management**: Predict performance impact before co-locating workloads
2. **Cloud Computing Optimization**: Optimize VM placement to minimize interference
3. **HPC Scheduling**: Intelligent job scheduling based on predicted performance degradation
4. **System Performance Debugging**: Identify performance bottlenecks and interference sources
5. **Capacity Planning**: Forecast resource requirements under various load conditions

## 🔬 Research Contributions

This framework demonstrates several key research contributions:

1. **Multi-Level Prediction**: Both scenario-level and time-series approaches to performance prediction
2. **Hardware-Software Bridge**: Effective use of low-level hardware counters for high-level performance prediction
3. **Cross-Workload Generalization**: Models trained on specific benchmarks can generalize to predict interference patterns
4. **Practical Applicability**: Real-world relevant scenarios with measurable performance improvements

## 📝 Future Work

- **Deep Learning Integration**: Explore neural networks for complex temporal patterns
- **Real-Time Prediction**: Online learning for dynamic workload adaptation
- **Multi-Node Systems**: Extend to distributed computing environments  
- **Heterogeneous Architectures**: Support for GPU and specialized accelerators
- **Automated Tuning**: Self-optimizing parameter selection based on workload characteristics

## 🤝 Contributing

We welcome contributions! Please see our contributing guidelines for:
- Code style and testing requirements
- Performance evaluation protocols
- Documentation standards
- Experimental validation procedures

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 📞 Contact

For questions, suggestions, or collaboration opportunities, please reach out to the development team.

---

*This framework (proof of concept) represents a significant step toward intelligent performance management in modern computing systems, bridging the gap between low-level hardware monitoring and high-level application performance optimization.*