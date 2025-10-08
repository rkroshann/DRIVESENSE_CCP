import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense
import tensorflow as tf

# Set random seeds for reproducibility
tf.random.set_seed(42)
np.random.seed(42)

df = pd.read_csv("healthy_ecu_data.csv")
features = ['rpm', 'engine_load', 'coolant_temp', 'throttle_pos', 'intake_temp']
X = df[features]
scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)

input_dim = X_scaled.shape[1]
input_layer = Input(shape=(input_dim,))
encoded = Dense(10, activation='relu')(input_layer)
encoded = Dense(5, activation='relu')(encoded)
decoded = Dense(10, activation='relu')(encoded)
decoded = Dense(input_dim, activation='sigmoid')(decoded)

autoencoder = Model(input_layer, decoded)
autoencoder.compile(optimizer='adam', loss='mse', metrics=['mae'])

# Train the model
print("Training autoencoder...")
history = autoencoder.fit(
    X_scaled, X_scaled, 
    epochs=50, 
    batch_size=32, 
    validation_split=0.1, 
    shuffle=True,
    verbose=1
)

# Save model using multiple formats for compatibility
print("Saving model...")
try:
    # Save as H5 format
    autoencoder.save("autoencoder.h5", save_format='h5')
    print("SUCCESS: Model saved as H5 format")
except Exception as e:
    print(f"WARNING: H5 save failed: {e}")
    try:
        # Fallback to Keras format
        autoencoder.save("autoencoder.keras")
        print("SUCCESS: Model saved as Keras format")
    except Exception as e2:
        print(f"ERROR: Keras save failed: {e2}")
        # Last resort: save weights only
        autoencoder.save_weights("autoencoder_weights.h5")
        print("SUCCESS: Model weights saved")

# Also save the scaler for consistency
import joblib
try:
    joblib.dump(scaler, 'scaler.pkl')
    print("SUCCESS: Scaler saved successfully!")
except Exception as e:
    print(f"WARNING: Scaler save failed: {e}")
    # Fallback: save scaler parameters manually
    import pickle
    with open('scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)
    print("SUCCESS: Scaler saved with pickle")
