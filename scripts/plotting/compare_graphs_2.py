import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

fig, ax = plt.subplots()
image = ax.imshow(paper)
ax.axis("off")

def update(frame):
    image.set_data(paper if frame % 2 == 0 else mine)
    return [image]

animation = FuncAnimation(
    fig,
    update,
    frames=20,
    interval=500,
    blit=True,
)

animation.save("blink.gif", writer="pillow")