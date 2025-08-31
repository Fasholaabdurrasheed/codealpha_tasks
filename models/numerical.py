import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

# Load the dataset
df = pd.read_csv('data/Iris.csv')
print("Dataset Information")
print(df.info())

# Feature and Target Separation 
X = df.drop(columns=['Id', 'Species'])

# Target Variables (One-Hot Encoding for categorical target variable)

y = df['Species']

encoder = OneHotEncoder(sparse_output=False)
y_encoded = encoder.fit_transform(y.values.reshape(-1, 1))
print("\nEncoded Target Variables (first 5 rows):")
print(y[:5].ravel())
print(y_encoded[:5]) # one-hot encoded target variable

# Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded)

# Scale numeric features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Train a RandomForestClassifier
clf = RandomForestClassifier(random_state=42)
clf.fit(X_train, np.argmax(y_train, axis=1)) # Convert one-hot encoded y_train back to single labels for training

# Make predictions
y_pred = clf.predict(X_test)
y_pred_labels = encoder.inverse_transform(np.eye(y_encoded.shape[1])[y_pred]) # Convert predictions back to original labels
y_test_labels = encoder.inverse_transform(y_test)
print(f"\nPredicted labels: {y_pred_labels.ravel()}")

# Evaluate the model 
accuracy = accuracy_score(y_test_labels, y_pred_labels)
print(f"\nModel Accuracy: {accuracy * 100:.2f}%")
print("\nClassification Report:\n", classification_report(y_test_labels, y_pred_labels))

# Confusion Matrix 
conf_matrix = confusion_matrix(np.argmax(y_test, axis=1), y_pred=y_pred)
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Oranges', xticklabels=encoder.categories_[0], yticklabels=encoder.categories_[0])
plt.title('Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.show()