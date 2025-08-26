import joblib 
from utils import format_input

# Load model 
model = joblib.load("models/iris_model.pkl")

# Example input data for prediction
input_data ={
    "SepalLengthCm": 5.1,
    "SepalWidthCm": 3.5,
    "PetalLengthCm": 1.4,
    "PetalWidthCm": 0.2

}

# Format the input data 
formatted_data = format_input(input_data)
# Make prediction
prediction = model.predict(formatted_data)
print(f"predicted Species: {prediction[0]}")