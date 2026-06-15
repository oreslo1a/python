# Machine Learning - Train/Test (https://www.w3schools.com/python/python_ml_train_test.asp)
"""
    Train/Test is a method to measure the accuracy of your model. It is called Train/Test because you split the data set into two sets: a training set and a testing set.
"""
import math
import numpy as np
from sklearn.metrics import r2_score
import matplotlib.pyplot as plt
np.random.seed(2)

x = np.random.normal(3, 1, 100) # Generate 100 samples with a mean of 3 and standard deviation of 1
#print(x)
y = np.random.normal(150, 40, 100) / x
#print(y)

# Display the Training Set

train_x = x[:80]
train_y = y[:80]

mymodel = np.poly1d(np.polyfit(train_x, train_y, 4))
myline = np.linspace(0, 6, 100)
r2 = r2_score(train_y, mymodel(train_x))

print(":: R-squared for training: ", r2) 

plt.scatter(train_x, train_y)
plt.plot(myline, mymodel(myline))
plt.show() 

# Bring in the Testing Set

test_x = x[80:]
test_y = y[80:]

r2 = r2_score(test_y, mymodel(test_x))
print(":: R-squared for test: ", r2) 

# Predict Values

m = 5
d = mymodel(m)
print(":: Predicted value for ", m, " minutes :", math.floor(d), ' dólares')