# Mogadishu Rent Intelligence Dashboard

A presentation-ready Dash application for exploring synthetic rental listings in Mogadishu and estimating monthly rent with a trained machine learning model.

The dashboard combines market analytics, interactive filtering, and AI-assisted rent prediction in one interface. It is designed for demonstrations, class projects, portfolio work, and model presentation.

Important: the dataset is synthetic. The numbers are useful for analytics and model demonstration, but they should not be treated as official market valuations or real rental prices.

## Screenshots

### Rental Pulse

![Rental Pulse overview](screenshots/overview.png)

### District Explorer

![District Explorer tab](screenshots/district-explorer.png)

### AI Rent Check

![AI Rent Check tab](screenshots/ai-rent-check.png)

## What The System Does

This project has three main dashboard sections:

1. Rental Pulse
   Shows the overall rental market story with headline statistics and charts:
   - Total homes analyzed
   - Median rent
   - Starter-rent share
   - Near-beach listing share
   - Market rent distribution
   - District rent ladder
   - Bedroom price curve
   - Property type mix

2. District Explorer
   Lets the user filter the market by district, property type, and rent range. The charts update around the selected market slice:
   - Size vs rent scatter plot
   - Rent spread box plot
   - District comparison
   - Build-year trend
   - Featured matching homes table

3. AI Rent Check
   Uses a trained rent model to estimate monthly rent from property details:
   - Location
   - Property type
   - Area in square meters
   - Year built
   - Bedrooms and bathrooms
   - Floors
   - Parking spaces
   - Distance to town
   - Distance to road
   - Security level
   - Nearby facilities
   - Near beach
   - Garden availability

The prediction view also compares the estimate against similar homes, the selected district median, and the full dataset median.

## Dataset

Main dataset file:

```text
mogadishu_rent_dataset_100k.csv
```

The app loads this file at startup and renames the target column from `price` to `Price` internally.

Dataset summary:

| Field | Value |
| --- | --- |
| Rows | 100,000 |
| Districts | 15 |
| Property types | Apartment, House, Villa |
| Rent range | $100 to $600 |
| Median rent | $338.81 |
| Average rent | $350.90 |
| Year built range | 1995 to 2025 |
| Near-beach share | 14.18% |
| Garden share | 38.37% |

Dataset columns:

| Column | Meaning |
| --- | --- |
| `Area_sq_m` | Home size in square meters |
| `Bedrooms` | Number of bedrooms |
| `Bathrooms` | Number of bathrooms |
| `Location` | Mogadishu district |
| `NearTown_km` | Distance to town center in kilometers |
| `NearRoad_km` | Distance to a major road in kilometers |
| `NearBeach` | Whether the home is near the beach |
| `YearBuilt` | Year the home was built |
| `HasGarden` | Whether the home has a garden |
| `PropertyType` | Apartment, House, or Villa |
| `NumberOfFloors` | Number of floors |
| `ParkingSpace` | Number of parking spaces |
| `SecurityLevel` | Security rating used by the synthetic dataset |
| `NearbyFacilities` | Count/rating of nearby facilities |
| `price` | Monthly rent target value |

The app also creates a `RentBand` category from the rent value:

| Rent band | Range |
| --- | --- |
| Starter | up to $150 |
| Value | $150 to $250 |
| Core | $250 to $350 |
| Premium | $350 to $450 |
| Upper | above $450 |

## Machine Learning Model

The deployed model file is:

```text
best_rent_model.joblib
```

The model summary file is:

```text
best_model_summary.json
```

Best model:

```text
HistGradientBoosting
```

Held-out test performance:

| Metric | Value |
| --- | --- |
| MAE | $9.08 |
| RMSE | $12.12 |
| R2 | 0.9829 |

Validation comparison from the training summary:

| Model | MAE | RMSE | R2 |
| --- | ---: | ---: | ---: |
| HistGradientBoosting | 9.11 | 12.18 | 0.9830 |
| ExtraTrees | 9.61 | 12.81 | 0.9812 |
| RandomForest | 9.84 | 13.06 | 0.9804 |
| GradientBoosting | 11.79 | 15.65 | 0.9719 |

At startup, the app loads the saved model, rebuilds a train/validation/test report from the dataset, and calculates permutation feature importance. Because of that, the first app load can take a few seconds.

## Project Structure

```text
rent system/
|-- app.py
|-- requirements.txt
|-- README.md
|-- best_model_summary.json
|-- best_rent_model.joblib
|-- mogadishu_rent_dataset_100k.csv
|-- rent_model_training.ipynb
|-- assets/
|   `-- style.css
`-- screenshots/
    |-- overview.png
    |-- district-explorer.png
    `-- ai-rent-check.png
```

Key files:

| File | Purpose |
| --- | --- |
| `app.py` | Main Dash application |
| `assets/style.css` | Dashboard styling |
| `requirements.txt` | Python dependencies |
| `rent_model_training.ipynb` | Notebook used for exploration and model training |
| `best_rent_model.joblib` | Saved trained model used by the app |
| `best_model_summary.json` | Model comparison and performance summary |
| `mogadishu_rent_dataset_100k.csv` | Main synthetic dataset |
| `screenshots/` | Images used in this README |

## Setup

Python 3.11 is recommended.

1. Clone the repository:

```powershell
git clone https://github.com/yuusufabdisalam/mogadishu-rent-prediction-ml.git
cd mogadishu-rent-prediction-ml
```

2. Create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

3. Install dependencies:

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

4. Run the dashboard:

```powershell
python app.py
```

5. Open the local app:

```text
http://127.0.0.1:8060/
```

## How To Use The Dashboard

Use `Rental Pulse` when you want a fast overview of the whole market. This tab is best for introducing the dataset and explaining the main rent patterns.

Use `District Explorer` when you want to compare a specific district, property type, or rent range. This tab is best for live analysis because every chart updates from the selected filters.

Use `AI Rent Check` when you want a rent estimate for a specific home. Change the property details on the left, then read the estimate, benchmark comparison, similar-home distribution, and model performance context on the right.

## Notes For GitHub

This repository intentionally includes the dataset CSV files and the saved model file because the app needs them to run locally.

Do not commit:

- `.venv/`
- `__pycache__/`
- local logs
- environment secrets
- temporary notebook checkpoints

Those files are already covered by `.gitignore`.

## Disclaimer

This project uses synthetic rental data for demonstration. It is not connected to a live real estate database, official valuation source, or verified rental marketplace. Predictions and charts should be used for learning, presentation, and portfolio purposes only.
