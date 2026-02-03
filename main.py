import yfinance as yf
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler

# 1. Download Data
print("Fetching Bitcoin data...")
data = yf.download('BTC-USD', period='2y', interval='1d')

# We only need the 'Close' price for this project
df = data[['Close']].copy()

# 2. Scaling (Neural Networks love 0-1 range)
scaler = MinMaxScaler(feature_range=(0, 1))
scaled_data = scaler.fit_transform(df)

# 3. Create the 10-day Sequences (Sliding Window)
def create_sequences(data, window_size=10):
    X = []
    y = []
    for i in range(window_size, len(data)):
        # Get the previous 10 days for X
        X.append(data[i-window_size:i, 0])
        # Get the current day (the 11th day) for y
        y.append(data[i, 0])
    return np.array(X), np.array(y)

X, y = create_sequences(scaled_data, window_size=10)

# 4. Reshape X for the LSTM
# LSTMs expect: [samples, time steps, features]
X = np.reshape(X, (X.shape[0], X.shape[1], 1))

print(f"Data Prepared!")
print(f"X shape: {X.shape} (Sequences, Days, Features)")
print(f"y shape: {y.shape}")

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout

# 1. Define the "Sequential" Model (Stacking layers like LEGOs)
model = Sequential()

# 2. Add the LSTM layer
# units=50: This is the number of memory cells. 
# input_shape: 10 days of 1 feature (price).
model.add(LSTM(units=50, return_sequences=False, input_shape=(X.shape[1], 1)))

# 3. Add a Dropout layer
# Helps the model stay honest by "forgetting" 20% of random data during training
model.add(Dropout(0.2))

# 4. Add the Output layer
# We want exactly 1 number: the price for Day 11.
model.add(Dense(units=1))

# 5. Compile the model
# 'adam' is the optimizer (the logic that improves the model)
# 'mean_squared_error' is the score (lower is better)
model.compile(optimizer='adam', loss='mean_squared_error')

print("\n--- Phase 2 Complete ---")
model.summary()

# --- Phase 3: Training ---
print("\nStarting Training... This might take a minute.")

# epochs=20: The model will look at the entire dataset 20 times
# batch_size=32: The model will look at 32 sequences before updating its "memory"
# validation_split=0.1: We save 10% of the data to test if the model is actually learning
history = model.fit(
    X, y, 
    epochs=20, 
    batch_size=32, 
    validation_split=0.1,
    verbose=1
)

print("\n--- Phase 3 Complete: Training Finished ---")