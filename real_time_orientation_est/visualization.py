"""Live display and full-recording plots for the IMU replay."""
import sys
import time
from collections import deque
from queue import Empty, SimpleQueue
from threading import Thread, Event

import numpy as np

ACC, GYRO, CI = "#0073b5", "#db6600", "#008255"
INK = "#263849"


def _traces(axes, weights=True):
    """Both displays use columns 0:2 for tilt, 2:5 for gyro, 5:8 for CI."""
    lines = []
    for i, name in enumerate(("Roll", "Pitch", "Yaw")):
        ax = axes[i]
        ax.set_ylabel(name + " (°)")
        if i < 2:
            line, = ax.plot([], [], lw=1.1, color=ACC, label="Accelerometer")
            lines.append((line, i))
        line, = ax.plot([], [], lw=1.35, color=GYRO, label="Gyroscope")
        lines.append((line, i + 2))
        line, = ax.plot([], [], lw=1.4, ls="--", color=CI, label="CI estimate")
        lines.append((line, i + 5))
    if weights:
        lines.extend(_weight_lines(axes[3]))
    return lines


def _weight_lines(ax):
    ax.set_ylabel("Tilt weight")
    ax.set_ylim(-0.04, 1.04)
    a, = ax.plot([], [], color=ACC, label="Accelerometer", lw=1.3)
    g, = ax.plot([], [], color=GYRO, label="Gyroscope", lw=1.3)
    return [(a, 8), (g, 9)]


def _style(axes):
    for ax in axes:
        ax.grid(True, color="#dae2e8", lw=0.65)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#95a5b1")
        ax.tick_params(colors=INK, labelsize=9)
        ax.yaxis.label.set_color(INK)
        ax.margins(x=0, y=0.1)
    for ax in axes[:-1]:
        ax.tick_params(labelbottom=False)
    axes[-1].set_xlabel("Recording time (s)")


def _update(lines, times, data):
    for line, column in lines:
        line.set_data(times, data[:, column])
        line.set_marker("." if len(times) == 1 else "None")


def _show(plt, *figures):
    # Avoid Qt's blocking SIGINT handler on Windows, which can fail on exit.
    if sys.platform == "win32" and "qt" in plt.get_backend().lower():
        plt.show(block=False)
        while True:
            active = next((f for f in figures if plt.fignum_exists(f.number)), None)
            if active is None:
                break
            active.canvas.flush_events()
            time.sleep(0.015)
    else:
        plt.show(block=True)


def live_display(estimates, window_s=10):
    """Keep all Matplotlib calls on the main thread."""
    import matplotlib.pyplot as plt

    pending = SimpleQueue()
    stop = Event()
    errors = []
    history = deque()

    def acquire():
        try:
            for sample in estimates:
                if stop.is_set():
                    break
                pending.put(sample)
        except Exception as error:
            pending.put(error)
        finally:
            pending.put(None)

    fig = plt.figure(figsize=(14, 8))
    grid = fig.add_gridspec(4, 2, width_ratios=[1, 1.75], left=.035,
                            right=.98, bottom=.09, top=.86, wspace=.23, hspace=.23)
    status = fig.suptitle("Starting IMU simulation", fontsize=14, color=INK)
    view = fig.add_subplot(grid[:, 0], projection="3d")
    view.set_title("Fused orientation")
    view.set(xlim=(-1, 1), ylim=(-1, 1), zlim=(-1, 1),
             xlabel="X", ylabel="Y", zlabel="Z")
    view.set_box_aspect((1, 1, 1))
    view.set_proj_type("ortho")
    body = []
    for label, color in zip("XYZ", ["tab:red", "tab:green", "tab:blue"]):
        line, = view.plot([], [], [], "o-", color=color, lw=3, ms=5, label=f"Body {label}")
        body.append(line)
    view.legend(loc="upper center", bbox_to_anchor=(0.5, 0), ncol=3, frameon=False)
    axes = [fig.add_subplot(grid[i, 1]) for i in range(4)]
    lines = _traces(axes)
    _style(axes)
    axes[0].legend(loc="lower center", bbox_to_anchor=(.5, 1.01), ncol=3, frameon=False)
    timer = fig.canvas.new_timer(interval=50)

    def refresh():
        changed = finished = False
        while True:
            try:
                item = pending.get_nowait()
            except Empty:
                break
            if item is None:
                finished = True
                timer.stop()
                break
            if isinstance(item, Exception):
                errors.append(item)
                plt.close(fig)
                return
            history.append(item)
            changed = True
            while history[0].t < item.t - window_s:
                history.popleft()
        if not history or not (changed or finished):
            return
        last = history[-1]
        times = [s.t for s in history]
        values = np.stack([s.values for s in history])
        _update(lines, times, values)
        for ax in axes:
            ax.set_xlim(max(0, last.t - window_s), max(window_s, last.t))
            ax.relim()
            ax.autoscale_view(scalex=False)
        for line, (x, y, z) in zip(body, last.rotation.as_matrix().T):
            line.set_data_3d([0, x], [0, y], [0, z])
        state = "Finished" if finished else "Running"
        status.set_text(f"{state}   |   {last.t:.2f} s   |   {last.values[10]:.2f} g"
                        f"   |   ACC {last.values[8]:.1%}   GYRO {last.values[9]:.1%}")
        fig.canvas.draw_idle()

    timer.add_callback(refresh)
    fig.canvas.mpl_connect("close_event", lambda event: stop.set())
    fig.canvas.draw()
    Thread(target=acquire, daemon=True).start()
    timer.start()
    try:
        _show(plt, fig)
    finally:
        stop.set()
        timer.stop()
    if errors:
        raise errors[0]


def plot_run(times, data, description, prefix, show=False):
    """Save both figures before opening any optional interactive windows."""
    if not show:
        import matplotlib
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def panel(title):
        fig, axes = plt.subplots(3, 1, sharex=True, figsize=(10, 7.2))
        fig.subplots_adjust(left=.105, right=.97, top=.83, bottom=.09, hspace=.17)
        fig.text(.105, .946, title, size=16, color=INK, weight="bold")
        fig.text(.105, .903, description, size=10, color=INK)
        _style(axes)
        return fig, axes

    def save(fig, axes, suffix):
        fig.legend(*axes[0].get_legend_handles_labels(), loc="lower left",
                   bbox_to_anchor=(.093, .834), ncol=3, frameon=False, fontsize=9)
        for ax in axes:
            ax.relim()
            ax.autoscale_view()
        fig.savefig(f"{prefix}_{suffix}.png", dpi=300, facecolor="white")
        if not show:
            plt.close(fig)

    fig, axes = panel("Orientation estimates")
    _update(_traces(axes, weights=False), times, data)
    save(fig, axes, "orientation")
    orientation = fig

    fig, axes = panel("Covariance Intersection")
    _update(_weight_lines(axes[0]), times, data)
    axes[1].axhline(1, ls="--", color="#6e838e", lw=1)
    axes[1].plot(times, data[:, 10], color=INK, lw=1.1)
    axes[1].set_ylabel("Specific force (g)")
    axes[2].plot(times, data[:, 11], color="#7753a6", lw=1.25)
    axes[2].set_ylabel("Tilt disagreement (°)")
    save(fig, axes, "weights")
    if show:
        _show(plt, orientation, fig)
