# Medical Insurance Cost Analysis & Prediction

Individual project using `insurance.csv`.

## Sections
1. Data Preprocessing
2. EDA & Visualization (Power BI dataset + dashboard guide; Python chart script also included)
3. Feature Engineering & Encoding
4. Linear Regression (Age -> Charges, matching the simple Section 4 workflow)
5. Simple Neural Network (High/Low Charges classification, adapting the Section 5 workflow)

## Setup
Install Python packages:
`pip install -r requirements.txt`

Run scripts from the project root in this order:
`python scripts/01_data_preprocessing.py`
`python scripts/02_eda_visualization.py`
`python scripts/03_feature_engineering_encoding.py`
`python scripts/04_linear_regression.py`
`python scripts/05_simple_neural_network.py`

## Power BI
Import `power_bi/insurance_powerbi.csv`. Follow `power_bi/Dashboard_Guide.txt` and create measures from `power_bi/DAX_Measures.txt`.

## Important adaptation notes
- The supplied insurance data has 1,338 records and 7 columns.
- It has no missing values and one exact duplicate; cleaning leaves 1,337 records.
- Section 4 uses Age as the single input feature and charges as the numeric target.
- Section 5 uses the median of charges to define Low/High. The $60 threshold in the lecture belongs to its shopping dataset and is not suitable for insurance charges.
- Neural network input is standardized to support model training.

Task 2 - GitHub Commands Practice
