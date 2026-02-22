#import libraries
import pandas as pd
import numpy as np

#step 2:set rando seed for reproductibility
np.random.seed(42)
#step 3: generate 300 rows of data
n = 300
X1 = np.random.normal(50, 10, n)  #feature 1
X2 = np.random.normal(30, 5, n)  #feature 2
X3 = np.random.normal(10, 2, n)  #feature 3

#step 4:generate target variable with some relationship +random noise
Y = 5 + 2 * X1 - 3 * X2 + 1.5 * X3 + np.random.normal(0, 5, n)
#step 5: combine into a dataframe
data = pd.DataFrame({'X1': X1, 'X2': X2, 'X3': X3, 'Y': Y})

#step 6:check first 5 rows
print(data.head())
#step 7:import the train_test_split function
from sklearn.model_selection import train_test_split

#step 8: define independent variables (x) and dependent variable (Y)
X = data[['X1', 'X2', 'X3']] #all input features
Y = data['Y']             #target variable

#step 9; split teh data
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size = 0.2, random_state = 42)


#step 10: print shapes to verify
print("X_train shape: ", X_train.shape)
print("X_test shape: ", X_test.shape)
print("Y_train shape:", Y_train.shape)
print("Y_test shape:", Y_test.shape)

#step 11 : import linear regresssion
from sklearn.linear_model import LinearRegression

 #step 12 create the linear regression model
model = LinearRegression()

#step 13 train the model on the training data
model.fit(X_train, Y_train)

#step 14 print the ocefficients and intercept
print("intercept_: ", model.intercept_)
print("coefficients_: ", model.coef_)

# Step 15: Predict Y values on the test set
Y_pred = model.predict(X_test)

# Step 16: Print first 5 predicted vs actual values safely
print("\nPredicted vs Actual:")
for i in range(5):
    pred = Y_pred[i].item() if hasattr(Y_pred[i], 'item') else Y_pred[i]  # ensure scalar
    actual = Y_test.iloc[i]  # pandas Series gives scalar
    print(f"Predicted: {pred:.2f}, Actual: {actual:.2f}")

    # Step 17: Import evaluation metrics
    from sklearn.metrics import r2_score, mean_squared_error

    # Step 18: Calculate R² score
    r2 = r2_score(Y_test, Y_pred)

    # Step 19: Calculate Mean Squared Error
    mse = mean_squared_error(Y_test, Y_pred)

    # Step 20: Print results
    print("\nModel Evaluation:")
    print(f"R² Score: {r2:.4f}")
    print(f"Mean Squared Error: {mse:.4f}")
