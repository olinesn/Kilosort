"""Opens the Kilosort GUI, saves a screenshot of it, and closes it.

Kilosort's GUI sends sys.stdout and sys.stderr to its own message box, so this
script reports through sys.__stdout__ and its exit code. The screenshot is the
check that the window actually draws (pyqtgraph's OpenGL views included).
Usage: python gui_smoke.py <screenshot.png>
"""
import sys
import traceback

import pyqtgraph as pg
from qtpy import QtCore, QtGui, QtWidgets

from kilosort.gui import DarkPalette, KilosortGUI

out = sys.argv[1] if len(sys.argv) > 1 else 'gui.png'
result = {'error': None}


def report(*args):
    print(*args, file=sys.__stdout__, flush=True)


def shoot():
    try:
        result['visible'] = gui.isVisible()
        result['size'] = (gui.width(), gui.height())
        # Render the window itself. A screen capture shows whatever is on top of it:
        # on the runner that was Windows' first-run privacy screen.
        shot = gui.grab()
        result['saved'] = shot.save(out)
        image = shot.toImage()
        # A window that never drew is one flat colour; count distinct colours on a grid.
        grid = [image.pixel(x, y) for x in range(0, image.width(), 8)
                for y in range(0, image.height(), 8)]
        result['colours'] = len(set(grid))
        # Kilosort draws in its dark palette; a light image is something else.
        result['mean_lightness'] = round(sum(QtGui.QColor(p).lightness() for p in grid) / len(grid))
    except Exception:
        result['error'] = traceback.format_exc()
    finally:
        app.quit()


app = QtWidgets.QApplication(sys.argv[:1])
app.setStyle('Fusion')
app.setPalette(DarkPalette())
pg.setConfigOption('useOpenGL', True)
gui = KilosortGUI(app, skip_load=True)
gui.show()
QtCore.QTimer.singleShot(5000, shoot)
app.exec_()

report('Qt platform:', app.platformName())
report('result:', {k: v for k, v in result.items() if k != 'error'})
if result['error']:
    report(result['error'])
    sys.exit(1)
if not (result.get('visible') and result.get('saved') and result.get('colours', 0) > 1
        and result.get('mean_lightness', 255) < 100):
    report('GUI check FAILED: window not visible, screenshot not saved, blank, or not dark like Kilosort')
    sys.exit(1)
report('GUI opened, drew, and closed OK; screenshot', out)
