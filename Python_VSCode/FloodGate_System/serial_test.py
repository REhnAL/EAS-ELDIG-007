
import serial

PORT = "COM8"
BAUD = 115200

with serial.Serial(PORT, BAUD, timeout=1) as stm:
    print(f"CONNECTED: {PORT}")
    print("-" * 60)

    while True:
        try:
            line = stm.readline().decode(
                "utf-8", errors="ignore"
            ).strip()

            if not line:
                continue

            data = line.split(",")

            if len(data) != 10:
                continue

            t, distance, adc, U, H, L, Q, servo, led, buzzer = data

            print(
                f"Time={t} ms | "
                f"US100={int(distance)/100:.2f} cm | "
                f"ADC={adc} | "
                f"S={U}{H}{L} | "
                f"Q={Q} | "
                f"Servo={servo}° | "
                f"LED={led} | "
                f"Buzzer={buzzer}"
            )

        except KeyboardInterrupt:
            print("\nDisconnected.")
            break

        except ValueError:
            continue
