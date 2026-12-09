# -*- coding: utf-8 -*-
"""
Created on Wed Feb 24 20:35:19 2021

@author: FIlip
"""


import pandas as pd
import numpy as np
from matplotlib import pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split,GridSearchCV, cross_val_score
from datetime import datetime
from sklearn.metrics import r2_score,mean_squared_error,roc_curve,confusion_matrix
from sklearn.preprocessing import LabelEncoder
from sklearn import svm


df = pd.read_csv('predictionQuery.csv')
df.head()

df = df.head(1000)


le = LabelEncoder()
df["destination"] = le.fit_transform(df["destination"])
Destination = list(le.classes_)


#Data set up as predictors and target
Delay_YesNo = df['DELAY']
df.drop(['DELAY'], axis=1, inplace=True)#Removing target variable

df = df.drop(["destination","Current_Stop"],axis = 1)
df = df.drop("Current_Time",axis = 1)
df = df.drop("vehicleID",axis = 1)
df = df.drop("lineID",axis = 1)
df = df.drop("TripTime",axis = 1)
df = df.drop("lon",axis = 1)
df = df.drop("lat",axis = 1)
#df = df.drop("Trip",axis = 1)

print('Dimension reduced to:')
print(len(df.columns))
df.describe()


X_train, X_test, y_train, y_test = train_test_split(df, Delay_YesNo, test_size=0.3, random_state=42)



startTimeGS = datetime.now()
rf = RandomForestClassifier()
param_grid = {'n_estimators': [10, 25],
#             'min_samples_split': [2, 4],
#             'min_samples_leaf': [2, 4],
#             'max_features': ['sqrt', 'log2'],
              "criterion" : ["gini", "entropy"]
             }
grid_rf = GridSearchCV(rf, param_grid, cv=10)
grid_rf.fit(X_train, y_train)
bestModel = grid_rf.best_estimator_
bestParameters = grid_rf.best_params_
gridScores = grid_rf.score
print('Random forest Grid Search with non-redundant variables took [', datetime.now() - startTimeGS, '] seconds.')
print(bestModel)
print(bestParameters)
gridScores

startTimeRF = datetime.now()

model = RandomForestClassifier(n_estimators = bestParameters.get('n_estimators'),
                               criterion = bestParameters.get('criterion'))

clf = svm.SVC(kernel='linear', C=1, random_state=42)
scores = cross_val_score(clf, X_train, y_train, cv=5)
print('Mean cross validation score is: ' + str(np.mean(scores)))

model.fit(X_train, y_train)
print('Random forest training and testing with with non-redundant variables took [', 
      datetime.now() - startTimeRF, '] seconds.')


Y_rf_pred = model.predict(X_test)

labels = [0, 1]
cm = confusion_matrix(y_test, Y_rf_pred,labels)

print('Accuracy: ' + str(np.round(100*float(cm[0][0]+cm[1][1])/float((cm[0][0]+cm[1][1] + cm[1][0] + cm[0][1])),2))+'%')
print('Recall: ' + str(np.round(100*float((cm[1][1]))/float((cm[1][0]+cm[1][1])),2))+'%')
print('Confusion matrix:')
print(cm)

fpr, tpr, _ = roc_curve(y_test, Y_rf_pred)
auc = np.trapz(fpr,tpr)
print('Area under the ROC curve: ' + str(auc))

fig = plt.figure(1)
plt.plot(fpr,tpr,color='green')
plt.xlabel('False positive rate (FPR)')
plt.ylabel('True positive rate (TPR)')
plt.title('Receiver operating characteristic (ROC)')

fig = plt.figure(2)
ax = fig.add_subplot(111)
cax = ax.matshow(cm)
plt.title('Confusion matrix for Random Forest classifier with original data')
fig.colorbar(cax)
ax.set_xticklabels([''] + labels)
ax.set_yticklabels([''] + labels)
plt.xlabel('Predicted')
plt.ylabel('True')
plt.show()




import os
os.environ['KMP_DUPLICATE_LIB_OK']='True'









