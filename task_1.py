# Import libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import  StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Load the Iris dataset from csv adjust the file path 
df = pd.read_csv('Iris.csv')
#  show the basic information about the dataset as provided

print(df.info())
print(df)
# Drop the 'Id' column as it is not needed for analysis 
df = df.drop(columns=['Id'], axis=1)

# Separate features and target variable
X = df.drop(columns=['Species'])
y =df['Species']

# mapping the target variable to numerical values for consistency
species_mapping = {'Iris-setosa': 0, 'Iris-versicolor': 1, 'Iris-virginica': 2}
# Encode the target variable
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)
# Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y_encoded,test_size=0.2, random_state=42, stratify=y_encoded)

# Features Scaling (standardization) good practice for many algorithms
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Initialize and train the Logistic Regression model
model = LogisticRegression(multi_class='multinomial',solver='lbfgs',random_state=42)
model.fit(X_train_scaled, y_train)

# Make prdictions on the test set
y_pred = model.predict(X_test_scaled)

# Evaluate the model
accuracy = accuracy_score(y_test, y_pred)
print(f"\nModel Accuracy: {accuracy * 100:.2f}%")

# Classification Report : provides precision, recall, f1-score for each class
# precision:the ratio of true positive predictions to the total predicted positives TP/(TP+FP)
# recall: the ratio of true positive predictions to the total actual positives TP/(TP+FN)
# f1-score: the harmonic mean of precision and recall 2*(precision*recall)/(precision+recall)
print(f"\nClassification Report:\n {classification_report(y_test, y_pred, target_names=['Setosa', 'Versicolor', 'Virginica'])}")

# Confusion Matrix
confusion_matrix = confusion_matrix(y_test, y_pred)
print(f"\nConfusiion Matrix:\n")
print(confusion_matrix)

# Visualizing the confusion matrix for better understanding
plt.figure(figsize=(12, 8))
sns.heatmap(confusion_matrix, annot=True, fmt='d', cmap='Blues', xticklabels=['Setosa', 'Versicolor', 'Virginica'],
            yticklabels=['Setosa', 'Versicolor', 'Virginica'])
plt.title('Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.show()

# Feature Importance
feature_importances = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)
print("\nFeature Importances:")
print(feature_importances)

# Plotting Feature Importances
plt.figure(figsize=(10, 6))
feature_importances.plot(kind='bar', color='skyblue')
plt.title('Feature Importances')
plt.xlabel('Features')
plt.ylabel('Importance Score')
plt.xticks(rotation=45)
plt.show()
