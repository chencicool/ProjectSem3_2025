from gpiozero import DigitalInputDevice
from datetime import datetime
from time import sleep

sensor = DigitalInputDevice(
    17,
    pull_up=None,
    active_state=True
)

print("Soil Moisture Monitoring System")
print("Raspberry Pi 5 - GPIO17")
print("Press Ctrl+C to stop")
print("-" * 45)

try:
    while True:
        value = sensor.value
        timestamp = datetime.now().strftime(
            "%Y-%m-%d %H:%M:%S"
        )

        print(f"{timestamp} | Sensor DO: {value}")

        sleep(1)

except KeyboardInterrupt:
    print("Monitoring stopped.")

finally:
    sensor.close()
