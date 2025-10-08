import pandas as pd
import numpy as np

np.random.seed(42)
data = {
    "rpm": np.random.normal(900, 30, 500),
    "engine_load": np.random.normal(14, 1.5, 500),
    "coolant_temp": np.random.normal(90, 2, 500),
    "throttle_pos": np.random.normal(14, 1.2, 500),
    "intake_temp": np.random.normal(35, 1.5, 500)
}
df = pd.DataFrame(data)
df.to_csv("healthy_ecu_data.csv", index=False)

df_test = df.copy()
df_test.loc[50:70, 'coolant_temp'] += 10  # simulate overheating
df_test.to_csv("test_ecu_data.csv", index=False)
