from pydobot import Dobot

try:
    dobot = Dobot(port="/dev/tty.usbserial-54320360971", verbose=False)
except Exception as e:
    print(e)

# Get current position
x, y, z, r, j1, j2, j3, j4 = dobot.pose()
print(f"Current position - x:{x} y:{y} z:{z} r:{r}")

# Move in x-axis by 10 units
new_x = x - 50
new_y = y - 100
new_z = z - 100
print(f"Moving to x:{new_x} y:{new_y} z:{new_z} r:{r}")
dobot.move_to(x, y, new_z, r, wait=True)

# Print new position
x, y, z, r, j1, j2, j3, j4 = dobot.pose()
print(f"New position - x:{x} y:{y} z:{z} r:{r}")

dobot.close()
