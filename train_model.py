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
import joblib

# Load the dataset
df = pd.read_csv('data/Iris.csv')

print("\n ▥-- Dataset Information---")
print(df.info())
print("\n ▥-- First 5 rows of the dataset---")
print(df.head())

# Feature and Target Separation
X = df.drop(columns=['Id', 'Species'])
y = df['Species']

# Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Preprocessing for numerical data: Scaling +  Classifier
Pipeline = Pipeline(steps=[
    ('scaler', StandardScaler()),
    ('model', RandomForestClassifier(random_state=42))
])

# Define the parameter grid for hyperparameter tuning 
param_grid = {
    'model__n_estimators': [50, 100, 200],
    'model__max_depth': [None, 10, 20, 30],
    'model__min_samples_split': [2, 5, 10]
}

# Initialize GridSearchCV for hyperparameter tuning 
grid_search = GridSearchCV(Pipeline, param_grid, cv=5, scoring='accuracy', n_jobs=-1, verbose=1)
grid_search.fit(X_train, y_train)
best_model = grid_search.best_estimator_
print("\n Best Parameters: ", grid_search.best_params_)
print(f"\n Best Cross-validation Accuracy: {grid_search.best_score_ * 100:.2f}%")

# Evaluate the model on the test set
y_pred = best_model.predict(X_test)
test_accuracy = accuracy_score(y_test, y_pred)
print(f"\n Test Set Accuracy: {test_accuracy * 100:.2f}%")
print("\n Classification Report:\n", classification_report(y_test, y_pred))

# Confusion Matrix
conf_matrix = confusion_matrix(y_test, y_pred, labels=best_model.classes_)
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues', xticklabels=best_model.classes_, yticklabels=best_model.classes_)
plt.title('Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.show()

# Feature Importance
feature_importances = pd.Series(best_model.named_steps['model'].feature_importances_, index=X.columns).sort_values(ascending=False)
print("\n Feature Importances:\n", feature_importances)

# Plotting Feature Importances
plt.figure(figsize=(10,6))
feature_importances.plot(kind='bar', color='skyblue')
plt.title('Feature Importances')
plt.xlabel('Features')
plt.ylabel('Importance Score')
plt.xticks(rotation=45)
plt.show()

# Save the trained model
joblib.dump(best_model, "models/iris_model.pkl")
print("\n Model saved to models/iris_model.pkl")