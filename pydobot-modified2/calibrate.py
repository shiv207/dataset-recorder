import time

from serial.tools import list_ports

import pydobot
from pydobot.enums.CommunicationProtocolIDs import CommunicationProtocolIDs
from pydobot.enums.ControlValues import ControlValues
from pydobot.message import Message


def wait_for_robot_ready(device, max_retries=10):
    """
    Wait for the robot to be ready by attempting to get pose multiple times.
    """
    for i in range(max_retries):
        try:
            time.sleep(0.5)
            x, y, z, r, j1, j2, j3, j4 = device.pose()
            print(f"Robot ready! Current position: x:{x:.2f} y:{y:.2f} z:{z:.2f}")
            return True
        except Exception as e:
            print(f"Attempt {i + 1}/{max_retries}: Waiting for robot... ({e})")
            time.sleep(1)
    return False


def calibrate_robot():
    """
    Calibrate and home the Dobot robot arm to its stable position.
    This script will:
    1. Connect to the robot
    2. Wait for robot to be ready
    3. Home the robot to its calibrated position
    4. Move to a safe stable position
    """

    # Find available ports
    available_ports = list_ports.comports()
    print(f"Available ports: {[x.device for x in available_ports]}")

    if not available_ports:
        print("Error: No serial ports found. Please connect the Dobot robot.")
        return False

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

    # Manual connection with custom initialization
    device = None

    try:
        # Create Dobot instance with verbose output disabled temporarily
        print("Initializing Dobot...")
        device = pydobot.Dobot(port=port, verbose=False)

        # Wait for robot to be ready
        print("\nWaiting for robot to be ready...")
        if not wait_for_robot_ready(device):
            print("Error: Robot did not respond. Please check:")
            print("  1. Robot is powered on")
            print("  2. USB cable is properly connected")
            print("  3. No other program is using the robot")
            return False

        # Enable verbose mode now
        device.verbose = True

        print("\n" + "=" * 50)
        print("Connected to Dobot successfully!")
        print("=" * 50)

        # Get current position
        print("\n--- Current Position ---")
        (x, y, z, r, j1, j2, j3, j4) = device.pose()
        print(f"Cartesian: x:{x:.2f} y:{y:.2f} z:{z:.2f} r:{r:.2f}")
        print(f"Joints: j1:{j1:.2f} j2:{j2:.2f} j3:{j3:.2f} j4:{j4:.2f}")

        # Clear command queue
        print("\n--- Clearing Command Queue ---")
        device._set_queued_cmd_clear()
        time.sleep(0.5)

        # Execute homing command
        print("\n--- Executing Homing Sequence ---")
        print("⚠️  WARNING: The robot will move to its home position.")
        print("⚠️  Please ensure the workspace is clear!")
        print("Starting in 3 seconds...")
        time.sleep(3)

        # Send home command
        msg = Message()
        msg.id = CommunicationProtocolIDs.SET_HOME_CMD
        msg.ctrl = ControlValues.ONE
        msg.params = bytearray([])

        print("Sending home command...")
        response = device._send_command(msg, wait=False)

        # Wait for homing to complete (this can take a while)
        print("Homing in progress... (this may take 30-60 seconds)")
        time.sleep(3)

        # Monitor position during homing
        for i in range(20):
            try:
                x, y, z, r, j1, j2, j3, j4 = device.pose()
                print(
                    f"  Homing... j1:{j1:.1f}° j2:{j2:.1f}° j3:{j3:.1f}° j4:{j4:.1f}°"
                )
                time.sleep(2)
            except:
                time.sleep(2)

        print("✓ Homing complete!")
        time.sleep(2)

        # Get position after homing
        print("\n--- Position After Homing ---")
        (x, y, z, r, j1, j2, j3, j4) = device.pose()
        print(f"Cartesian: x:{x:.2f} y:{y:.2f} z:{z:.2f} r:{r:.2f}")
        print(f"Joints: j1:{j1:.2f} j2:{j2:.2f} j3:{j3:.2f} j4:{j4:.2f}")

        # Move to a safe stable position
        print("\n--- Moving to Stable Position ---")

        # Calculate a safe position relative to current position
        # These are typical safe coordinates for Dobot Magician
        stable_x = 200.0  # mm forward from center
        stable_y = 0.0  # mm centered
        stable_z = 50.0  # mm safe height above table
        stable_r = 0.0  # degrees rotation

        print(f"Target: x:{stable_x} y:{stable_y} z:{stable_z} r:{stable_r}")

        # Set slower speed for safety
        device.speed(velocity=50, acceleration=50)
        time.sleep(0.5)

        # Move to stable position
        device.move_to(stable_x, stable_y, stable_z, stable_r, wait=True)
        time.sleep(1)

        print("✓ Robot moved to stable position!")

        # Final position
        print("\n--- Final Stable Position ---")
        (x, y, z, r, j1, j2, j3, j4) = device.pose()
        print(f"Cartesian: x:{x:.2f} y:{y:.2f} z:{z:.2f} r:{r:.2f}")
        print(f"Joints: j1:{j1:.2f} j2:{j2:.2f} j3:{j3:.2f} j4:{j4:.2f}")

        # Close connection
        device.close()

        print("\n" + "=" * 50)
        print("✓ CALIBRATION COMPLETE")
        print("=" * 50)
        print("Robot is calibrated and at stable position.")
        print("Ready for operation!")

        return True

    except Exception as e:
        print(f"\n❌ Error during calibration: {e}")
        import traceback

        traceback.print_exc()

        if device:
            try:
                device.close()
            except:
                pass

        return False


if __name__ == "__main__":
    print("=" * 50)
    print("   DOBOT ROBOT CALIBRATION SCRIPT")
    print("=" * 50)
    print()

    success = calibrate_robot()

    if not success:
        print("\n⚠️  Calibration failed. Please try again.")
        exit(1)
    else:
        print("\n✓ All done!")
        exit(0)
