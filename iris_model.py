
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score,accuracy_score,classification_report,confusion_matrix
from sklearn.linear_model import LogisticRegression,LinearRegression,Ridge,Lasso,Perceptron
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_openml,load_digits,load_iris,load_breast_cancer
import seaborn as sns
import joblib
iris=load_iris()
x=iris.data
y=iris.target
df=pd.DataFrame(x,columns=iris.feature_names)
df['species']=y
print(df.head())
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2)
model=LogisticRegression()
model.fit(x_train,y_train)
y_pred=model.predict(x_test)

print("predicted:",y_pred[:10])
print("actual:",y_test[:10])
#accuracy
print("accuracy:",accuracy_score(y_test,y_pred))
print("classification  report:",classification_report(y_test,y_pred))


cm=confusion_matrix(y_test,y_pred)
sns.heatmap(cm,annot=True)
plt.show()
#save model
joblib.dump(model,"iris.pkl")
