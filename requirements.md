# BharatDemand AI - Requirements Document

## Problem Statement

Small and mid-scale Indian hotels lack affordable, explainable demand forecasting tools. Existing revenue management systems are expensive (often $500-5000/month), opaque in their decision-making, and designed primarily for large hotel chains. This results in:

- Poor pricing decisions due to lack of demand visibility
- Revenue loss from suboptimal inventory management
- Inefficient capacity utilization
- Inability to compete with larger chains that have sophisticated revenue management

## Target Users and Stakeholders

### Primary Users
- Hotel managers and owners of small to mid-scale properties (10-100 rooms)
- Revenue managers at independent hotels and small chains
- Hospitality MSMEs across Indian cities

### Secondary Stakeholders
- Hotel staff involved in pricing decisions
- Property management system vendors (potential integration partners)
- Hospitality consultants serving the MSME segment

### User Characteristics
- Limited technical expertise in data science or ML
- Need actionable insights, not raw predictions
- Require explanations to trust and act on recommendations
- Budget-conscious, seeking affordable solutions

## Business Goals

1. Provide accurate demand forecasts to enable better pricing and inventory decisions
2. Democratize revenue management intelligence for Indian hospitality MSMEs
3. Increase hotel revenue through improved capacity utilization
4. Build trust through explainable AI that shows reasoning behind predictions
5. Create a scalable solution deployable across multiple Indian cities

## Functional Requirements

### FR1: Demand Forecasting
- System must predict city-level hotel demand for configurable forecast horizons (7, 14, 30 days)
- Forecasts must include point estimates and confidence intervals
- System must support multiple cities with independent models

### FR2: Ensemble Modeling
- System must combine predictions from LightGBM, XGBoost, and Prophet models
- Ensemble weights must be optimized based on validation performance
- Individual model predictions must be accessible for debugging

### FR3: Feature Engineering
- System must extract seasonality features (day of week, month, holidays)
- System must compute trend and lag features from historical data
- System must handle Indian-specific calendar events and festivals

### FR4: Model Training and Optimization
- System must support hyperparameter tuning using Optuna
- Training pipeline must be reproducible with version control
- System must validate models on holdout data before deployment

### FR5: Explainability
- System must provide feature importance for each prediction
- System must identify key drivers of demand changes
- Explanations must be human-readable and actionable

### FR6: Data Management
- System must ingest aggregated city-level reservation data
- System must handle missing data and outliers gracefully
- System must store historical predictions for performance tracking

### FR7: User Interface
- System must present forecasts in visual format (charts/graphs)
- System must highlight significant demand changes
- System must provide decision-support recommendations

## Non-Functional Requirements

### NFR1: Accuracy
- Forecast MAPE (Mean Absolute Percentage Error) must be < 15% on validation data
- System must outperform naive baseline (last year same period) by at least 20%

### NFR2: Explainability
- Explanations must be generated within 2 seconds of prediction
- Feature importance must account for at least 80% of prediction variance

### NFR3: Performance
- Inference latency must be < 5 seconds for 30-day forecast
- System must support concurrent requests from multiple users
- Training pipeline must complete within 4 hours per city

### NFR4: Scalability
- System must scale to 50+ cities without architecture changes
- Data storage must handle 5+ years of historical data per city
- Model retraining must be parallelizable across cities

### NFR5: Reliability
- System uptime must be > 99% (excluding planned maintenance)
- Failed predictions must fallback to last successful forecast
- Data pipeline must include validation checks and alerts

### NFR6: Maintainability
- Code must follow Python best practices (PEP 8)
- Models must be versioned and reproducible
- System must include comprehensive logging

### NFR7: Cost Efficiency
- Infrastructure costs must be < ₹10,000/month for 10 cities
- System must run on modest compute resources (4 CPU, 16GB RAM)

## System Constraints

### Technical Constraints
- Must work with aggregated city-level data (not property-specific)
- Limited to historical reservation data (no external data sources initially)
- Must operate with potentially sparse data (some cities may have < 2 years history)

### Business Constraints
- Target market has limited budget for SaaS subscriptions
- Users require Hindi/English bilingual support (future consideration)
- Must comply with Indian data privacy regulations

### Resource Constraints
- Development team: 1-3 developers
- Timeline: Hackathon prototype → MVP in 3 months
- Initial deployment: Cloud-based with option for on-premise

## Assumptions

1. City-level aggregated data is representative of individual hotel demand patterns
2. Historical reservation data is available in structured format (CSV/JSON)
3. Users have basic understanding of demand forecasting concepts
4. Internet connectivity is available for cloud-based deployment
5. Hotels maintain digital records of reservations
6. Demand patterns are learnable from 1-2 years of historical data

## Risks

### Technical Risks
- **Data Quality**: Inconsistent or incomplete historical data may degrade model accuracy
  - Mitigation: Implement robust data validation and imputation strategies
  
- **Model Drift**: Demand patterns may change due to external factors (pandemics, economic shifts)
  - Mitigation: Implement monitoring and automated retraining triggers

- **Scalability**: Performance degradation when scaling to many cities
  - Mitigation: Design for horizontal scaling from the start

### Business Risks
- **User Adoption**: Users may not trust AI predictions without sufficient explanation
  - Mitigation: Prioritize explainability and provide educational content

- **Competition**: Larger players may enter the affordable RMS market
  - Mitigation: Focus on India-specific features and MSME needs

- **Data Access**: Hotels may be reluctant to share reservation data
  - Mitigation: Use aggregated city-level data, ensure data privacy

## Success Metrics

### Model Performance Metrics
- MAPE < 15% on 7-day forecasts
- MAPE < 20% on 30-day forecasts
- Ensemble outperforms best individual model by > 5%

### Business Impact Metrics
- 10+ hotels using the system within 6 months of launch
- Average revenue increase of 8-12% for users (measured via surveys)
- User satisfaction score > 4/5 on explainability

### Technical Metrics
- System uptime > 99%
- Average inference latency < 3 seconds
- Model retraining cycle < 24 hours per city

### Adoption Metrics
- 50% of users log in weekly
- 70% of users act on at least one recommendation per month
- User retention rate > 60% after 3 months

## Scope Boundaries

### In Scope
- City-level demand forecasting
- Ensemble ML models (LightGBM, XGBoost, Prophet)
- Explainable predictions with feature importance
- Historical data ingestion and storage
- Basic visualization and reporting
- Model training and retraining pipeline

### Out of Scope (Initial Release)
- Property-specific forecasting
- Automated pricing recommendations
- Real-time pricing adjustments
- Integration with PMS systems
- Mobile application
- Multi-language support
- External data sources (weather, events, competitors)
- Revenue optimization algorithms
- Channel management integration

### Future Considerations
- Property-level granularity
- Prescriptive pricing recommendations
- Integration with popular PMS platforms
- Advanced visualization dashboards
- Mobile app for on-the-go access
- Incorporation of external signals (events, weather)
