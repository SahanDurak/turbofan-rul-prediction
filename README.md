# Turbofan RUL Prediction

Predictive maintenance on the NASA C-MAPSS turbofan dataset, combining classical ML baselines with a physics-aware deep learning model — wrapped in a production-grade MLOps setup (DVC + MLflow + DagsHub).

**Status:** 🚧 Work in progress

## Motivation

Standard RUL prediction papers optimize for statistical metrics like RMSE without asking whether the model is *physically plausible* or *economically useful*. This project explores both:

- **Physics-aware loss**: Penalizes non-monotonic RUL predictions (wear cannot decrease over time)
- **Cost-based evaluation**: Beyond RMSE — how much would this model actually save vs. fixed-interval maintenance?

## Stack

- **Language:** Python 3.12
- **ML:** PyTorch, scikit-learn, XGBoost
- **MLOps:** DVC (data versioning), MLflow (experiment tracking), DagsHub (host)
- **Env:** uv

## Project Structure


├── data/ # Datasets (managed by DVC, not in git)
│ ├── raw/ # Original C-MAPSS files
│ └── processed/ # Feature-engineered data
├── notebooks/ # EDA + prototyping
├── src/turbofan_rul/ # Reusable modules (data loading, models, training)
├── models/ # Trained model artifacts
├── reports/figures/ # Plots for the README
└── tests/ # Unit tests

## Setup

```bash
git clone https://github.com/SahanDurak/turbofan-rul-prediction.git
cd turbofan-rul-prediction
uv sync
```

## Dataset

NASA C-MAPSS Turbofan Engine Degradation Simulation Dataset.  
*Details on download & DVC-tracked version coming with the first data commit.*

## Roadmap

- [x] Project scaffolding (uv, DVC, MLflow via DagsHub)
- [ ] EDA + baseline (RandomForest / XGBoost)
- [ ] Feature engineering (rolling stats, degradation signals)
- [ ] LSTM with physics-aware custom loss (PyTorch)
- [ ] Cost-based evaluation vs. fixed-interval maintenance baseline
- [ ] Reproducible pipeline (DVC stages) + CI

## License

MIT
