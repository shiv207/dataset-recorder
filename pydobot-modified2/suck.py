import time
from serial.tools import list_ports
import pydobot

def test_suck():
    # Find available ports
    available_ports = list_ports.comports()
    print(f"Available ports: {[x.device for x in available_ports]}")

    if not available_ports:
        print("Error: No serial ports found. Please connect the Dobot robot.")
        return

    # Filter for USB serial ports (prefer usbserial, tty.usb, COM ports)
    usb_ports = [
        p
        for p in available_ports
        if "usbserial" in p.device.lower()
        or "tty.usb" in p.device.lower()
        or p.device.startswith("COM")
    ]

    if usb_ports:
        port = usb_ports[0].device
        print(f"Found USB serial port: {port}")
    else:
        port = available_ports[0].device
        print(f"Warning: No USB serial port found, using: {port}")

    print(f"Attempting to connect to port: {port}")

    try:
        device = pydobot.Dobot(port=port, verbose=True)
        print("Connected to Dobot")

        print("Enabling suction...")
        device.suck(True)
        
        print("Waiting for 5 seconds...")
        time.sleep(10)
        
        print("Disabling suction...")
        device.suck(False)
        
        device.close()
        print("Done")

    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    test_suck()
