# Diamond Price Prediction

An end-to-end Machine Learning project that predicts diamond prices based on their physical characteristics and quality attributes. The project uses Python, Scikit-learn and Flask to build a regression-based prediction system with a web interface.

## Project Overview

Diamond pricing depends on several characteristics, including carat weight, cut, colour, clarity and physical dimensions.

The objective of this project is to develop a Machine Learning model that learns patterns from historical diamond data and estimates the price of a diamond based on its features.

This project covers the major stages of a Machine Learning workflow, including data exploration, preprocessing, model training, evaluation and deployment through a Flask web application.

## Problem Statement

Estimating diamond prices manually can be challenging because multiple characteristics influence their market value.

This project explores how regression algorithms can learn relationships between diamond attributes and their prices to generate price predictions.

## Technologies Used

<<<<<<< HEAD
| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical computations |
| Matplotlib | Data visualisation |
| Seaborn | Exploratory data analysis |
| Scikit-learn | Data preprocessing and Machine Learning |
| Flask | Web application development |
| HTML/CSS | Web interface |
| Git & GitHub | Version control and project hosting |
=======
| Technology   | Purpose                                 |
| ------------ | --------------------------------------- |
| Python       | Core programming language               |
| Pandas       | Data manipulation and analysis          |
| NumPy        | Numerical computations                  |
| Matplotlib   | Data visualisation                      |
| Seaborn      | Exploratory data analysis               |
| Scikit-learn | Data preprocessing and Machine Learning |
| Flask        | Web application development             |
| HTML/CSS     | Web interface                           |
| Git & GitHub | Version control and project hosting     |
>>>>>>> 7b2a29b (Improve model training and enhance UI)

## Dataset Description

The project uses a gemstone dataset containing diamond characteristics and their corresponding prices.

### Input Features

<<<<<<< HEAD
| Feature | Description |
|---|---|
| Carat | Weight of the diamond |
| Cut | Quality of the diamond cut |
| Color | Diamond colour grade |
| Clarity | Diamond clarity grade |
| Depth | Total depth percentage |
| Table | Width of the top facet relative to the widest point |
| X | Length in mm |
| Y | Width in mm |
| Z | Depth in mm |
=======
| Feature | Description                                         |
| ------- | --------------------------------------------------- |
| Carat   | Weight of the diamond                               |
| Cut     | Quality of the diamond cut                          |
| Color   | Diamond colour grade                                |
| Clarity | Diamond clarity grade                               |
| Depth   | Total depth percentage                              |
| Table   | Width of the top facet relative to the widest point |
| X       | Length in mm                                        |
| Y       | Width in mm                                         |
| Z       | Depth in mm                                         |
>>>>>>> 7b2a29b (Improve model training and enhance UI)

**Target Variable:** `price`

The `id` column is removed because it is not required for price prediction.

## Project Workflow

The project follows an end-to-end Machine Learning workflow.

### 1. Data Ingestion

- Load the gemstone dataset using Pandas.
- Inspect the dataset structure.
- Check missing values and duplicate records.
- Separate input features and the target variable.

### 2. Exploratory Data Analysis (EDA)

Exploratory analysis is performed to understand the dataset and identify relationships between diamond characteristics and prices.

Visualisations include:

- Diamond price distribution.
- Price vs. carat relationship.
- Price distribution by cut.
- Price distribution by colour.
- Correlation heatmap.

### 3. Data Preprocessing

The preprocessing workflow includes:

**Numerical Features**
<<<<<<< HEAD
=======

>>>>>>> 7b2a29b (Improve model training and enhance UI)
- Missing-value imputation using the median.
- Feature scaling using StandardScaler.

**Categorical Features**
<<<<<<< HEAD
=======

>>>>>>> 7b2a29b (Improve model training and enhance UI)
- Missing-value imputation using the most frequent value.
- Ordinal encoding for cut, colour and clarity.
- Feature scaling using StandardScaler.

Scikit-learn's `Pipeline` and `ColumnTransformer` are used to organise the preprocessing operations.

### 4. Model Training

The project explores four regression algorithms:

<<<<<<< HEAD
| Algorithm | Description |
|---|---|
| Linear Regression | Models linear relationships between input features and the target |
| Lasso Regression | Uses L1 regularisation |
| Ridge Regression | Uses L2 regularisation |
| ElasticNet Regression | Combines L1 and L2 regularisation |
=======
| Algorithm             | Description                                                       |
| --------------------- | ----------------------------------------------------------------- |
| Linear Regression     | Models linear relationships between input features and the target |
| Lasso Regression      | Uses L1 regularisation                                            |
| Ridge Regression      | Uses L2 regularisation                                            |
| ElasticNet Regression | Combines L1 and L2 regularisation                                 |
>>>>>>> 7b2a29b (Improve model training and enhance UI)

### 5. Model Evaluation

The regression models are evaluated using:

- **MAE (Mean Absolute Error):** Measures the average absolute difference between actual and predicted prices.
- **RMSE (Root Mean Squared Error):** Measures prediction error while giving more weight to larger errors.
- **R² Score:** Measures how much variation in the target variable is explained by the model.

An Actual vs. Predicted Price visualisation is also generated to inspect model predictions.

### 6. Prediction Application

A Flask-based web application provides an interface for entering diamond characteristics and obtaining a predicted price.

The application uses the trained model and preprocessing components through the prediction pipeline.

## Project Structure

```text
DiamondPricePrediction/
│
├── artifacts/
│   └── Saved model and preprocessing files
│
├── logs/
│   └── Application and training logs
│
├── notebooks/
│   ├── data/
│   │   └── gemstone.csv
│   ├── EDA.py
│   └── Model_Training.py
│
├── src/
│   ├── components/
│   │   ├── data_ingestion.py
│   │   ├── data_transformation.py
│   │   └── model_trainer.py
│   │
│   ├── pipelines/
│   │   ├── prediction_pipeline.py
│   │   └── training_pipeline.py
│   │
│   ├── exception.py
│   ├── logger.py
│   └── utils.py
│
├── templates/
│   ├── form.html
│   └── index.html
│
├── app.py
├── setup.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation and Setup

Follow these steps to run the project locally.

### 1. Clone the repository

```bash
git clone https://github.com/siddharth-gautam90/Diamond-Price-Prediction.git


### 2. Navigate to the project directory

```bash
cd Diamond-Price-Prediction
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the Flask application

```bash
python app.py
```

Open the local address displayed in your terminal in a web browser.

## Key Learning Outcomes

Through this project, I explored and implemented:

- End-to-end Machine Learning project structure.
- Exploratory Data Analysis and data visualisation.
- Numerical and categorical feature preprocessing.
- Missing-value handling and feature scaling.
- Ordinal encoding.
- Scikit-learn pipelines and ColumnTransformer.
- Regression algorithms and model evaluation.
- Flask integration with a Machine Learning prediction pipeline.
- Git and GitHub project management.

<<<<<<< HEAD
## Author

**Siddharth Gautam**
Project link : http://127.0.0.1:5000/predict
GitHub: https://github.com/siddharth-gautam90
=======

## Project Status

The core Machine Learning implementation and Flask application have been developed. GitHub publication and cloud deployment are the next steps.

## Author

**Siddharth Gautam**

GitHub: https://github.com/siddharth-gautam90

---

_This project was developed as a practical exploration of Machine Learning, regression algorithms and end-to-end application development._
>>>>>>> 7b2a29b (Improve model training and enhance UI)
