import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
# data Ingestions step
df = pd.read_csv('notebooks/data/gemstone.csv')
df.head()
df.isnull().sum()
# no missing values present in the data
df.info()
df = df.drop(labels=['id'], axis=1)
# Independent and dependent features
x = df.drop(labels=['price'], axis=1)
y = df['price']
x, y

df.head()
df.duplicated().sum()

#define which columns should be ordinal-encoded and which should be scaled
# #Segregate numerical and categorical columns

numerical_columns = x.select_dtypes(exclude=["object", "string", "category"]).columns.tolist()
categorical_columns = x.select_dtypes(include=["object", "string", "category"]).columns.tolist()



cut_categories = ['Fair', 'Good', 'Very Good', 'Premium', 'Ideal']
color_categories = ['D', 'E', 'F', 'G', 'H', 'I', 'J']
clarity_categories = ['I1', 'SI2', 'SI1', 'VS2', 'VS1', 'VVS2', 'VVS1', 'IF']


# Automate feature E
from sklearn.impute import SimpleImputer # Handling missing values
from sklearn.preprocessing import StandardScaler # Handling Feature scaling
from sklearn.preprocessing import OrdinalEncoder # Handling missing values

# Pipelines 
from sklearn.pipeline import Pipeline # automate FE
from sklearn.compose import ColumnTransformer # Handling missing values

 #Data transformation
# Numerical Pipeline
num_pipeline = Pipeline(
    steps=[
        ('imputer', SimpleImputer(strategy='median')), # handle miss values by mean
        ('scaler', StandardScaler())
    ]
)

# CCategorical Pipeline
cat_pipeline = Pipeline(
    steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')), # miss val replace by mode values 
        ('ordinalencoder', OrdinalEncoder(categories=[cut_categories, color_categories, clarity_categories])),# rank by encoder cat to numerical 
        ('scaler', StandardScaler())
    ]
)
preprocessor = ColumnTransformer([
        ('num_pipeline',num_pipeline, numerical_columns), # handle miss values by mean
        ('cat_pipeline', cat_pipeline, categorical_columns)
    ]
)



from sklearn.model_selection import train_test_split,  cross_validate
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.30, random_state=30)

# Debugging 
# print("X_train columns:", x_train.columns.tolist())
# print("Numerical columns:", numerical_columns)
# print("Categorical columns:", categorical_columns)


x_train = preprocessor.fit_transform(x_train)
x_test = preprocessor.transform(x_test)
# print("Training Data Shape :", x_train.shape)
# print("Testing Data Shape : ", x_test.shape)

# Model training 

# Machine Learning Models
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import (
    RandomForestRegressor,
    AdaBoostRegressor,
    GradientBoostingRegressor
)
from sklearn.svm import LinearSVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor

# Evaluation Metrics
from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error
)

regression = LinearRegression()
regression.fit(x_train,y_train)
regression.coef_
regression.intercept_

# Train multiple mmodels

# - n_jobs=-1 allows supported models to use available CPU cores.
# - n_neighbors=5 explicitly sets the KNN neighbourhood size.

# Model evaluation
models = {
    "Linear Regression": LinearRegression(),
    "Ridge": Ridge(),
    "Lasso": Lasso(),
    "Random Forest Regressor": RandomForestRegressor(
        random_state=42, n_jobs=-1),
    "Linear Support Vector Regressor": LinearSVR(
    random_state=42,max_iter=10000),
    "AdaBoost Regressor": AdaBoostRegressor(random_state=42),
    "K Neighbors Regressor": KNeighborsRegressor(
        n_neighbors=5,n_jobs=-1),
    "Decision Tree Regressor": DecisionTreeRegressor(random_state=42),
    "Gradient Boosting Regressor": GradientBoostingRegressor(random_state=42)
} 

# Model Evaluation Function
def evaluate_model(true, predicted):
    mae=mean_absolute_error(true, predicted)
    mse=mean_squared_error(true, predicted)
    rmse=np.sqrt(mean_squared_error(true, predicted))
    r2=r2_score(true, predicted)
    
    return mae, mse, rmse, r2

# Model Training and Evaluation

model_list = []
r2_list = []
results = []

trained_models = {}

for model_name, model in models.items():

    print(f"\nTraining: {model_name}")

    # Model Training
    # x_train- contains training features
    # y_train contains actual diamond prices
    model.fit(x_train, y_train)

    # Predictions
    y_train_pred = model.predict(x_train)
    y_test_pred = model.predict(x_test)

    # Training Evaluation
    train_mae, train_mse, train_rmse, train_r2 = evaluate_model(y_train, y_train_pred)

    # Testing Evaluation
    test_mae, test_mse, test_rmse, test_r2 = evaluate_model(y_test, y_test_pred)

    # Store model
    trained_models[model_name] = model

    model_list.append(model_name)
    r2_list.append(test_r2)

    # Store results
    results.append({
        "Model": model_name,
        "Train MAE": train_mae,
        "Test MAE": test_mae,
        "Train RMSE": train_rmse,
        "Test RMSE": test_rmse,
        "Train R2": train_r2,
        "Test R2": test_r2
    })

    # Display Results
    print("\nTraining Performance")

    print(f"MAE:  {train_mae:.4f}")
    print(f"RMSE: {train_rmse:.4f}")
    print(f"R2:   {train_r2:.4f}")

    print("\nTesting Performance")

    print(f"MAE:  {test_mae:.4f}")
    print(f"RMSE: {test_rmse:.4f}")
    print(f"R2:   {test_r2:.4f}")

    # Actual vs Predicted Graph
    plt.figure(figsize=(8, 5))
    plt.scatter(y_test, y_test_pred, alpha=0.5)

    min_value = min(y_test.min(), y_test_pred.min())
    max_value = max(y_test.max(), y_test_pred.max())

    plt.plot(
        [min_value, max_value],
        [min_value, max_value],
        'r--',
        label='Perfect Prediction'
    )

    plt.xlabel("Actual Price")
    plt.ylabel("Predicted Price")
    plt.title(f"Actual vs Predicted - {model_name}")
    plt.legend()
    plt.tight_layout()
    plt.show()

    print("=" * 60)
    
# Final Model Comparison
# Single comparison table containing the performance of all nine models

results_df = pd.DataFrame(results)
results_df = results_df.sort_values(
    by="Test R2",ascending=False)

print("\nFinal Model Compare")
print(results_df.to_string(index=False))

# Overfitting Analysis
results_df["R2 Difference"] = (
    results_df["Train R2"] - results_df["Test R2"]
)

print("\nOVERFITTING ANALYSIS")
print(
    results_df[
        ["Model", "Train R2", "Test R2", "R2 Difference"]
    ].to_string(index=False)
)
