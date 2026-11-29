import math


from opt3mf.gcode import Analysis
from opt3mf.quality import bottom_shell_defect


def plate(layers):
    a = Analysis()
    a.features = ["Bottom surface", "Internal solid infill"]
    a.layers.extend(dict(z=.2 * i, h=.2) for i in range(1, len(layers) + 1))
    for i, roads in enumerate(layers, 1):
        for start, end, y, width in roads:
            length = end - start
            for field, value in dict(x0=start, x1=end, y0=y, y1=y, height=.2, width=.4,
                                     feat=int(i > 1), layer=i, path_length_xy=length,
                                     volume=length * .2 * (width - .2 * (1 - math.pi / 4))).items():
                getattr(a, field).append(value)
    return a


def test_missing_bottom_is_checked_using_stock_samples():
    roads = [(0., 4., 0., .45)]
    stock = plate([roads, roads, roads])
    incomplete = plate([[], roads, roads])
    assert "0.000 mm against 0.600 mm" in bottom_shell_defect(stock, incomplete, .6)["message"]
