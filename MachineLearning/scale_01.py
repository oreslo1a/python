# Machine Learning - Scale (https://www.w3schools.com/python/python_ml_scale.asp)
"""
    When your data has different values, and even different measurement units, it can be difficult to compare them.
"""
import pandas as pd
from sklearn import linear_model
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings("ignore", category=UserWarning)
scale = StandardScaler()

df = pd.read_csv("MachineLearning/data.csv")
#print(df.to_string()) 

X = df[['Weight', 'Volume']]
y = df['CO2']

scaledX = scale.fit_transform(X)
#print(scaledX)

regr = linear_model.LinearRegression()
regr.fit(scaledX, y)

w = 2300 # kg
v = 1.3 # lt
scaled = scale.transform([[w, v]])

predictedCO2 = regr.predict([scaled[0]])
print(":: Weight: ", w, "kg and Volume ", v, "lt are CO2: ", predictedCO2) 

