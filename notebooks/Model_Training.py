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
y = df[['price']]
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
print("X_train columns:", x_train.columns.tolist())
print("Numerical columns:", numerical_columns)
print("Categorical columns:", categorical_columns)


x_train = pd.DataFrame(preprocessor.fit_transform(x_train),
                       columns=preprocessor.get_feature_names_out())
x_test = pd.DataFrame(preprocessor.transform(x_test),
                       columns=preprocessor.get_feature_names_out())
x_train.head()

# Model training 
from sklearn.linear_model import LinearRegression, Lasso, Ridge, ElasticNet
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
regression = LinearRegression()
regression.fit(x_train,y_train)
regression.coef_
regression.intercept_

# Evaluate error
def evaluate_error(true, predicted):
    mae = mean_absolute_error(true, predicted)
    mse = mean_squared_error(true, predicted)
    rmse = np.sqrt(mean_squared_error(true, predicted))
    r2 = r2_score(true, predicted)
    
    return mae, rmse, r2

# Train multiple mmodels
# Model evaluation
models = {
    'LinearRegression' : LinearRegression(),
    'Lasso':Lasso(),
   "Ridge" : Ridge(),
  'ElasticNet' : ElasticNet()
}
trained_model_list = []
model_list = []
r2_list = []

for i in range(len(list(models))):
    model = list(models.values())[i]
    model.fit(x_train, y_train)

    # Make predictions
    y_pred = model.predict(x_test)
    
    # 6. Actual vs Predicted Price

    plt.figure(figsize=(8, 5))
    plt.scatter(y_test, y_pred, alpha=0.5)
    plt.xlabel("Actual Price")
    plt.ylabel("Predicted Price")
    plt.title(f"Actual vs Predicted Price - {list(models.keys())[i]}")
    plt.show() 
 
    
    mae , rmse, r2_squared = evaluate_error(y_test, y_pred)
    print(list(models.keys())[i])
    model_list.append(list(models.keys())[i])
    
    print("Model Training Performance")
    print("Rmse", rmse)
    print("MAE", mae)
    print("R2_scored", r2_squared *100)

    r2_list.append(r2_squared)
    print('=' * 35)
    print('\n')


    

