import time
from serial.tools import list_ports
import pydobot

def run_sequence():
    # Port detection
    available_ports = list_ports.comports()
    print(f"Available ports: {[x.device for x in available_ports]}")
    
    # Filter out unlikely ports
    candidate_ports = [
        p.device for p in available_ports 
        if "Bluetooth" not in p.device 
        and "debug-console" not in p.device
        and "wlan" not in p.device
    ]

    if not candidate_ports:
        print("Error: No suitable serial ports found (ignoring Bluetooth/Debug).")
        print("Please check USB connection.")
        return

    # Prefer USB serial
    usb_ports = [p for p in candidate_ports if "usbserial" in p or "tty.usb" in p or "COM" in p]
    port = usb_ports[0] if usb_ports else candidate_ports[0]
    
    print(f"Connecting to {port}")

    try:
        device = pydobot.Dobot(port=port, verbose=True)
        print("Connected")

        # 1. Suck for 3 seconds
        print("Starting suction...")
        device.suck(True)
        print("Waiting 3 seconds...")
        time.sleep(3)

        # Get current pose
        (x, y, z, r, j1, j2, j3, j4) = device.pose()
        print(f"Current pose: x={x}, y={y}, z={z}, r={r}")

        # 2. Move 100 above (Z)
        target_z = z + 100
        print(f"Moving Z up by 100 to {target_z}...")
        device.move_to(x, y, target_z, r, wait=True)

        # 3. Move 200 (Y)
        target_y = y - 300
        print(f"Moving Y by 200 to {target_y}...")
        device.move_to(x, target_y, target_z, r, wait=True)

        # 4. Stop suction
        print("Releasing suction...")
        device.suck(False)

        device.close()
        print("Done")

    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    run_sequence()
