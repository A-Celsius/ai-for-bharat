# BharatDemand AI - Design Document

## System Overview

BharatDemand AI is a demand forecasting and decision-support system for Indian hospitality MSMEs. The system uses an ensemble of machine learning models to predict city-level hotel demand and provides explainable insights to support pricing and inventory decisions.

The architecture follows a modular pipeline design with clear separation between data ingestion, feature engineering, model training, inference, and explainability layers. The system is designed for human-in-the-loop decision-making rather than automated pricing.

## Architecture Diagram Description

### Training Pipeline Architecture

```
┌─────────────────────────────────────────────────────────────────────────┐
│                              TRAINING                                    │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                          │
│                         ┌──────────────┐                                │
│                         │              │                                │
│                         │  MEGA BASE   │                                │
│                         │              │                                │
│                         └──────┬───────┘                                │
│                                │                                         │
│                    ┌───────────┴───────────┐                            │
│                    │                       │                            │
│                    ▼                       ▼                            │
│            ┌──────────────┐       ┌──────────────┐                     │
│            │              │       │              │                     │
│            │  Clustering  │       │   Sampling   │◄─────┐              │
│            │              │       │              │      │              │
│            └──────────────┘       └──────┬───────┘      │              │
│                                          │              │              │
│                                          │              │              │
│                    ┌─────────────────────┘              │              │
│                    │                                    │              │
│                    ▼                                    │              │
│         ┌────────────────────────┐                      │              │
│         │  ┌──────────────────┐  │                      │              │
│         │  │  Reservations    │  │                      │              │
│         │  │   Extraction     │  │                      │              │
│         │  │      </>         │  │                      │              │
│         │  └────────┬─────────┘  │                      │              │
│         │           │            │                      │              │
│         │           ▼            │                      │              │
│         │  ┌──────────────────┐  │                      │              │
│         │  │ Data Ingestion   │  │                      │              │
│         │  │      and         │  │                      │              │
│         │  │  Preprocessing   │  │                      │              │
│         │  └────────┬─────────┘  │                      │              │
│         └───────────┼────────────┘                      │              │
│                     │                                   │              │
│                     ▼                                   │              │
│              ┌─────────────┐                            │              │
│              │             │                            │              │
│              │  ACTIVE DB  │────────────────────────────┘              │
│              │             │                                           │
│              └──────┬──────┘                                           │
│                     │                                                  │
│                     │                                                  │
│       ┌─────────────┴─────────────┐                                   │
│       │                           │                                   │
│       ▼                           ▼                                   │
│  ┌──────────────────────────────────────┐                             │
│  │   Demand Forecasting                 │                             │
│  │  ┌────────────────────────────────┐  │                             │
│  │  │  Prophet                       │  │                             │
│  │  ├────────────────────────────────┤  │                             │
│  │  │  LightGBM                      │  │        ┌─────────┐          │
│  │  ├────────────────────────────────┤  │        │   🧠    │          │
│  │  │  XGBoost                       │  │───────►│   AI    │          │
│  │  └────────────────────────────────┘  │        │         │          │
│  └──────────────────────────────────────┘        └────┬────┘          │
│                                                        │               │
│                                                        ▼               │
│                                              ┌──────────────────┐     │
│                                              │   Optimised      │     │
│                                              │   Parameters     │     │
│                                              └──────────────────┘     │
│                                                                        │
└────────────────────────────────────────────────────────────────────────┘
```

### Inference/Retraining Pipeline Architecture

```
┌─────────────────────────────────────────────────────────────────────────┐
│                            RETRAINING                                    │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                          │
│   ┌───────┐           ┌─────────────┐                                  │
│   │       │           │             │                                  │
│   │ Input │──────────►│  ACTIVE DB  │                                  │
│   │       │           │             │                                  │
│   └───────┘           └──────┬──────┘                                  │
│                              │                                          │
│                              │                                          │
│                    ┌─────────┴──────────┐                              │
│                    │                    │                              │
│                    ▼                    ▼                              │
│            ┌──────────────┐     ┌──────────────┐                       │
│            │   Extracts   │     │   Extracts   │                       │
│            ├──────────────┤     ├──────────────┤                       │
│            │  Occupancy   │     │  Hotel Info  │                       │
│            └──────┬───────┘     └──────┬───────┘                       │
│                   │                    │                               │
│                   └──────────┬─────────┘                               │
│                              │                                          │
│                              ▼                                          │
│                      ┌──────────────┐                                  │
│                      │              │                                  │
│                      │   Sampling   │                                  │
│                      │              │                                  │
│                      └──────┬───────┘                                  │
│                             │                                           │
│                   ┌─────────┴─────────┐                                │
│                   │                   │                                │
│                   ▼                   ▼                                │
│          ┌─────────────────┐  ┌─────────────────┐                     │
│          │    Demand       │  │    Cluster      │                     │
│          │  Forecasting    │  │   Prediction    │                     │
│          └────────┬────────┘  └────────┬────────┘                     │
│                   │                    │                               │
│                   └──────────┬─────────┘                               │
│                              │                                          │
│                              ▼                                          │
│                   ┌─────────────────────┐                              │
│                   │    Competitor       │                              │
│                   │    Evaluation       │                              │
│                   └──────────┬──────────┘                              │
│                              │                                          │
│                              ▼                                          │
│                   ┌─────────────────────┐                              │
│                   │       Rate          │                              │
│                   │   Optimisation      │                              │
│                   └──────────┬──────────┘                              │
│                              │                                          │
│                              ▼                                          │
│                         ┌─────────┐                                    │
│                         │  ⚪     │                                    │
│                         │  Rates  │                                    │
│                         └─────────┘                                    │
│                                                                          │
└──────────────────────────────────────────────────────────────────────────┘
```

### Detailed System Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        Data Sources Layer                        │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐          │
│  │ Historical   │  │  Calendar    │  │   External   │          │
│  │ Reservations │  │    Data      │  │  Data (TBD)  │          │
│  └──────────────┘  └──────────────┘  └──────────────┘          │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│                     Data Ingestion Layer                         │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │  Data Validator → Data Cleaner → Data Aggregator        │   │
│  └──────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│                      Storage Layer (MongoDB)                     │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐          │
│  │   Raw Data   │  │  Processed   │  │   Models &   │          │
│  │  Collection  │  │   Features   │  │  Predictions │          │
│  └──────────────┘  └──────────────┘  └──────────────┘          │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│                   Feature Engineering Layer                      │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │  Seasonality → Trend → Lag Features → Holiday Features  │   │
│  └──────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│                    Model Training Layer                          │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐          │
│  │  LightGBM    │  │   XGBoost    │  │   Prophet    │          │
│  │  + Optuna    │  │   + Optuna   │  │              │          │
│  └──────────────┘  └──────────────┘  └──────────────┘          │
│                              ↓                                   │
│                    ┌──────────────────┐                          │
│                    │ Ensemble Weights │                          │
│                    │   Optimization   │                          │
│                    └──────────────────┘                          │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│                      Inference Layer                             │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │  Load Models → Generate Features → Ensemble Predict     │   │
│  └──────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│                    Explainability Layer                          │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │  SHAP Values → Feature Importance → Insight Generator   │   │
│  └──────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│                         API Layer                                │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │  REST API (FastAPI) → Authentication → Rate Limiting    │   │
│  └──────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│                    Presentation Layer                            │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐          │
│  │  Dashboard   │  │    Charts    │  │  Insights    │          │
│  │   (Plotly)   │  │  (Plotly)    │  │   Panel      │          │
│  └──────────────┘  └──────────────┘  └──────────────┘          │
└─────────────────────────────────────────────────────────────────┘
```

## Component Breakdown

### 1. Data Ingestion Module

**Purpose**: Validate, clean, and aggregate raw reservation data

**Components**:
- `DataValidator`: Checks data schema, types, and completeness
- `DataCleaner`: Handles missing values, outliers, and inconsistencies
- `DataAggregator`: Aggregates property-level data to city-level

**Input**: CSV/JSON files with reservation records
**Output**: Cleaned, aggregated time-series data stored in MongoDB

**Key Functions**:
```python
validate_schema(data: pd.DataFrame) -> ValidationResult
clean_outliers(data: pd.DataFrame, method: str) -> pd.DataFrame
aggregate_to_city(data: pd.DataFrame, city: str) -> pd.DataFrame
```

### 2. Feature Engineering Module

**Purpose**: Transform raw time-series into ML-ready features

**Components**:
- `SeasonalityExtractor`: Day of week, month, quarter features
- `TrendExtractor`: Moving averages, growth rates
- `LagFeatureGenerator`: Historical demand lags (7, 14, 30 days)
- `HolidayFeatureGenerator`: Indian holidays and festivals

**Feature Categories**:
- **Temporal**: day_of_week, month, quarter, week_of_year
- **Lag**: demand_lag_7, demand_lag_14, demand_lag_30
- **Rolling**: rolling_mean_7, rolling_std_7, rolling_mean_30
- **Holiday**: is_holiday, days_to_holiday, days_from_holiday
- **Trend**: demand_growth_rate, yoy_growth

**Key Functions**:
```python
extract_seasonality(df: pd.DataFrame) -> pd.DataFrame
compute_lag_features(df: pd.DataFrame, lags: List[int]) -> pd.DataFrame
add_holiday_features(df: pd.DataFrame, calendar: HolidayCalendar) -> pd.DataFrame
```

### 3. Model Training Pipeline

**Purpose**: Train and optimize individual models and ensemble

#### 3.1 Individual Model Training

**LightGBM Configuration**:
```python
lgbm_params = {
    'objective': 'regression',
    'metric': 'mape',
    'boosting_type': 'gbdt',
    'num_leaves': [20, 50, 100],  # Optuna search space
    'learning_rate': [0.01, 0.1],
    'feature_fraction': [0.6, 0.9]
}
```

**XGBoost Configuration**:
```python
xgb_params = {
    'objective': 'reg:squarederror',
    'eval_metric': 'mape',
    'max_depth': [3, 7, 10],  # Optuna search space
    'learning_rate': [0.01, 0.1],
    'subsample': [0.6, 0.9]
}
```

**Prophet Configuration**:
```python
prophet_params = {
    'seasonality_mode': 'multiplicative',
    'yearly_seasonality': True,
    'weekly_seasonality': True,
    'daily_seasonality': False,
    'holidays': indian_holidays_df
}
```

#### 3.2 Hyperparameter Optimization

**Optuna Strategy**:
- Objective: Minimize MAPE on validation set
- Trials: 100 per model
- Sampler: TPE (Tree-structured Parzen Estimator)
- Pruner: MedianPruner for early stopping

**Key Functions**:
```python
optimize_lightgbm(X_train, y_train, X_val, y_val, n_trials=100) -> Dict
optimize_xgboost(X_train, y_train, X_val, y_val, n_trials=100) -> Dict
train_prophet(df: pd.DataFrame, params: Dict) -> ProphetModel
```

### 4. Ensemble Strategy

**Purpose**: Combine predictions from multiple models for improved accuracy

**Ensemble Method**: Weighted average with optimized weights

**Weight Optimization**:
- Minimize MAPE on validation set
- Constraint: weights sum to 1.0, all weights ≥ 0
- Method: Scipy optimize with SLSQP

**Ensemble Formula**:
```
final_prediction = w1 * lgbm_pred + w2 * xgb_pred + w3 * prophet_pred
where w1 + w2 + w3 = 1.0
```

**Confidence Intervals**:
- Compute prediction variance from individual model disagreement
- Generate 80% and 95% confidence bands
- Use bootstrap resampling for uncertainty quantification

**Key Functions**:
```python
optimize_ensemble_weights(predictions: Dict, y_true: np.array) -> np.array
ensemble_predict(models: Dict, X: pd.DataFrame, weights: np.array) -> np.array
compute_confidence_intervals(predictions: Dict, level: float) -> Tuple
```

### 5. Inference Workflow

**Purpose**: Generate forecasts for specified horizon

**Workflow Steps**:
1. Load trained models and ensemble weights from storage
2. Fetch latest historical data from MongoDB
3. Generate features for forecast horizon
4. Run predictions through each model
5. Combine using ensemble weights
6. Compute confidence intervals
7. Store predictions in database
8. Return results to API layer

**Forecast Horizons**:
- Short-term: 7 days (highest accuracy)
- Medium-term: 14 days
- Long-term: 30 days

**Key Functions**:
```python
load_models(city: str, version: str) -> Dict[str, Model]
generate_forecast(city: str, horizon: int) -> ForecastResult
update_forecast_cache(city: str, forecast: ForecastResult) -> None
```

### 6. Explainability Layer

**Purpose**: Generate human-readable explanations for predictions

**Components**:
- `SHAPExplainer`: Compute SHAP values for feature importance
- `InsightGenerator`: Convert SHAP values to natural language insights
- `ChangeDetector`: Identify significant demand changes

**Explanation Types**:
1. **Feature Importance**: Top 5 features driving the prediction
2. **Demand Drivers**: Why demand is increasing/decreasing
3. **Anomaly Alerts**: Unusual patterns detected
4. **Actionable Insights**: Suggested actions based on forecast

**Example Insights**:
- "Demand is 15% higher than usual due to upcoming Diwali festival"
- "Weekend effect is the primary driver, contributing +20% to baseline"
- "Demand shows declining trend over next 2 weeks, consider promotional pricing"

**Key Functions**:
```python
compute_shap_values(model: Model, X: pd.DataFrame) -> np.array
generate_insights(shap_values: np.array, features: pd.DataFrame) -> List[str]
detect_anomalies(forecast: np.array, historical: np.array) -> List[Anomaly]
```

### 7. Storage Layer

**Database**: MongoDB

**Collections**:

**raw_data**:
```json
{
  "city": "Mumbai",
  "date": "2024-01-15",
  "demand": 850,
  "source": "aggregated",
  "timestamp": "2024-01-15T00:00:00Z"
}
```

**features**:
```json
{
  "city": "Mumbai",
  "date": "2024-01-15",
  "features": {
    "day_of_week": 1,
    "month": 1,
    "demand_lag_7": 820,
    "rolling_mean_7": 835,
    "is_holiday": false
  }
}
```

**models**:
```json
{
  "city": "Mumbai",
  "model_type": "ensemble",
  "version": "v1.2.0",
  "trained_at": "2024-01-10T12:00:00Z",
  "metrics": {
    "mape": 12.5,
    "rmse": 45.2
  },
  "model_path": "s3://models/mumbai/v1.2.0/ensemble.pkl",
  "weights": [0.35, 0.40, 0.25]
}
```

**predictions**:
```json
{
  "city": "Mumbai",
  "forecast_date": "2024-01-20",
  "generated_at": "2024-01-15T10:00:00Z",
  "horizon": 7,
  "prediction": 920,
  "confidence_80": [880, 960],
  "confidence_95": [850, 990],
  "explanations": ["Weekend effect +15%", "Holiday proximity +8%"]
}
```

**Indexing Strategy**:
- Compound index on (city, date) for fast time-series queries
- Index on forecast_date for prediction retrieval
- TTL index on predictions (90 days retention)

### 8. API Layer

**Framework**: FastAPI

**Endpoints**:

**POST /api/v1/forecast**
```json
Request:
{
  "city": "Mumbai",
  "horizon": 7,
  "include_explanations": true
}

Response:
{
  "city": "Mumbai",
  "forecast": [
    {"date": "2024-01-16", "demand": 920, "confidence_80": [880, 960]},
    ...
  ],
  "explanations": ["Weekend effect +15%", ...],
  "generated_at": "2024-01-15T10:00:00Z"
}
```

**GET /api/v1/cities**
```json
Response:
{
  "cities": ["Mumbai", "Delhi", "Bangalore"],
  "total": 3
}
```

**POST /api/v1/train**
```json
Request:
{
  "city": "Mumbai",
  "retrain": true
}

Response:
{
  "status": "training_started",
  "job_id": "train-mumbai-20240115",
  "estimated_completion": "2024-01-15T14:00:00Z"
}
```

**Authentication**: JWT-based authentication
**Rate Limiting**: 100 requests/hour per user
**Caching**: Redis cache for frequently requested forecasts (5-minute TTL)

### 9. Deployment Architecture

**Environment**: AWS (or equivalent cloud provider)

**Components**:

**Compute**:
- EC2 instances (t3.medium) for API servers
- EC2 instances (c5.xlarge) for training jobs
- Auto-scaling group for API layer (2-5 instances)

**Storage**:
- MongoDB Atlas (M10 cluster) for data storage
- S3 for model artifacts and backups
- Redis ElastiCache for caching

**Orchestration**:
- Docker containers for all services
- Docker Compose for local development
- ECS or Kubernetes for production orchestration

**CI/CD**:
- GitHub Actions for automated testing
- Automated deployment on merge to main
- Blue-green deployment strategy

**Monitoring**:
- CloudWatch for infrastructure metrics
- Custom metrics for model performance
- Alerting on prediction errors and system failures

**Cost Optimization**:
- Spot instances for training jobs
- S3 lifecycle policies for old data
- Reserved instances for stable workloads

### 10. Scalability Strategy

**Horizontal Scaling**:
- Stateless API servers behind load balancer
- Independent model training per city (parallelizable)
- Sharded MongoDB for data distribution

**Vertical Scaling**:
- Larger instances for training as data grows
- Memory optimization for feature engineering

**Data Partitioning**:
- Partition by city for independent scaling
- Time-based partitioning for historical data

**Caching Strategy**:
- Cache forecasts for 5 minutes (reduce compute)
- Cache feature computations for repeated requests
- Pre-compute forecasts for popular cities

**Performance Targets**:
- Support 50 cities with current architecture
- Scale to 200+ cities with sharding
- Handle 1000 concurrent API requests

### 11. Monitoring and Retraining Strategy

**Model Monitoring**:
- Track prediction accuracy (MAPE) daily
- Compare predictions vs actuals with 7-day lag
- Alert if MAPE exceeds threshold (20%)

**Data Drift Detection**:
- Monitor feature distributions weekly
- Detect significant shifts using KL divergence
- Alert on distribution changes > 0.3

**Retraining Triggers**:
- Scheduled: Monthly retraining for all cities
- Performance-based: Retrain if MAPE > 20% for 3 consecutive days
- Data-based: Retrain when new data exceeds 10% of training set

**Retraining Pipeline**:
1. Fetch latest data from MongoDB
2. Run feature engineering
3. Train models with Optuna optimization
4. Validate on holdout set
5. If performance improves, deploy new model
6. If performance degrades, keep current model and alert

**A/B Testing**:
- Shadow mode: Run new model alongside current
- Compare performance for 7 days
- Gradual rollout: 10% → 50% → 100% traffic

**Logging**:
- Log all predictions with timestamps
- Log feature values for debugging
- Log model versions and parameters
- Retain logs for 90 days

**Alerting**:
- Slack/email alerts for model performance degradation
- PagerDuty for system failures
- Weekly performance reports to stakeholders

## Technology Stack Summary

**Core ML**:
- Python 3.9+
- LightGBM 3.3+
- XGBoost 1.7+
- Prophet 1.1+
- Optuna 3.0+
- SHAP 0.41+

**Data & Storage**:
- MongoDB 5.0+
- Redis 7.0+
- Pandas 1.5+
- NumPy 1.23+

**API & Web**:
- FastAPI 0.95+
- Uvicorn (ASGI server)
- Plotly 5.14+ (visualization)

**Infrastructure**:
- Docker
- AWS (EC2, S3, ECS)
- GitHub Actions

**Development**:
- Pytest (testing)
- Black (code formatting)
- Pylint (linting)
- Jupyter (experimentation)
