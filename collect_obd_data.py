import obd
import pandas as pd
from time import sleep

connection = obd.OBD()
commands = {
    "rpm": obd.commands.RPM,
    "engine_load": obd.commands.ENGINE_LOAD,
    "coolant_temp": obd.commands.COOLANT_TEMP,
    "throttle_pos": obd.commands.THROTTLE_POS,
    "intake_temp": obd.commands.INTAKE_TEMP
}

data_log = []
for _ in range(100):
    row = {}
    for key, cmd in commands.items():
        response = connection.query(cmd)
        row[key] = response.value.magnitude if response.value else None
    data_log.append(row)
    sleep(1)

df_live = pd.DataFrame(data_log)
df_live.to_csv("live_obd_data.csv", index=False)
print("Live data saved to live_obd_data.csv")
