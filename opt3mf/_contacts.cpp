// Connected components for the same finite-width road contacts as yolo_scoring.
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <new>
#include <unordered_map>
#include <vector>

// Mirrors section_scoring.Z_CONTACT_MM; see there for the 0.001 mm rationale.
static const double Z_CONTACT = .001;

namespace {
struct Road {
    double x, y, u, v, low, high, width, volume;
    double left, right, front, back;
    Py_ssize_t stroke;
};
struct Cell {
    int x, y, z;
    bool operator==(const Cell &b) const { return x == b.x && y == b.y && z == b.z; }
};
struct Hash {
    size_t operator()(const Cell &c) const {
        return uint32_t(c.x) * 73856093u ^ uint32_t(c.y) * 19349663u ^ uint32_t(c.z) * 83492791u;
    }
};
struct Forest {
    std::vector<Py_ssize_t> parent;
    Py_ssize_t count;
    explicit Forest(Py_ssize_t n) : parent(n), count(n) {
        for (Py_ssize_t i = 0; i < n; ++i)
            parent[i] = i;
    }
    Py_ssize_t root(Py_ssize_t i) {
        while (parent[i] != i) {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        return i;
    }
};

double side(double x, double y, double u, double v, double px, double py) {
    return (u - x) * (py - y) - (v - y) * (px - x);
}
double point_distance(double x, double y, const Road &r) {
    double vx = r.u - r.x, vy = r.v - r.y, len = vx * vx + vy * vy;
    double t = len == 0 ? 0 : std::clamp(((x - r.x) * vx + (y - r.y) * vy) / len, 0., 1.);
    return std::hypot(x - r.x - t * vx, y - r.y - t * vy);
}
bool touches(const Road &a, const Road &b, PyObject *distance) {
    if (b.low > a.high + Z_CONTACT || b.high < a.low - Z_CONTACT || b.left > a.right + 1e-8 ||
        b.right < a.left - 1e-8 || b.front > a.back + 1e-8 || b.back < a.front - 1e-8)
        return false;
    double s = side(b.x, b.y, b.u, b.v, a.x, a.y), t = side(b.x, b.y, b.u, b.v, a.u, a.v);
    double p = side(a.x, a.y, a.u, a.v, b.x, b.y), q = side(a.x, a.y, a.u, a.v, b.u, b.v);
    if (s && t && p && q && (s > 0) != (t > 0) && (p > 0) != (q > 0))
        return true;
    double d = std::min({point_distance(a.x, a.y, b), point_distance(a.u, a.v, b),
                         point_distance(b.x, b.y, a), point_distance(b.u, b.v, a)});
    double limit = (a.width + b.width) / 2;
    // Python's hypot and the platform libm can round differently at contact.
    if (std::abs(d - limit) <= 1e-12 * std::max(1., limit)) {
        PyObject *result =
            PyObject_CallFunction(distance, "dddddddd", a.x, a.y, a.u, a.v, b.x, b.y, b.u, b.v);
        if (!result)
            return false;
        d = PyFloat_AsDouble(result);
        Py_DECREF(result);
    }
    return d <= limit;
}

bool xy_pair(PyObject *pair, double &x, double &y) {
    if ((!PyTuple_CheckExact(pair) && !PyList_CheckExact(pair)) ||
        PySequence_Fast_GET_SIZE(pair) != 2)
        return false;
    PyObject **items = PySequence_Fast_ITEMS(pair);
    if (!PyFloat_CheckExact(items[0]) || !PyFloat_CheckExact(items[1]))
        return false;
    x = PyFloat_AS_DOUBLE(items[0]);
    y = PyFloat_AS_DOUBLE(items[1]);
    return true;
}

PyObject *inside_ring(PyObject *, PyObject *args) {
    PyObject *point, *ring;
    if (!PyArg_UnpackTuple(args, "inside_ring", 2, 2, &point, &ring))
        return nullptr;
    double x, y, ax, ay;
    if (!xy_pair(point, x, y) || (!PyList_CheckExact(ring) && !PyTuple_CheckExact(ring)))
        Py_RETURN_NOTIMPLEMENTED;
    const Py_ssize_t count = PySequence_Fast_GET_SIZE(ring);
    if (!count)
        Py_RETURN_FALSE;
    PyObject **vertices = PySequence_Fast_ITEMS(ring);
    if (!xy_pair(vertices[0], ax, ay))
        Py_RETURN_NOTIMPLEMENTED;
    bool inside = false;
    for (Py_ssize_t i = 0; i < count; ++i) {
        double bx, by;
        if (!xy_pair(vertices[i + 1 == count ? 0 : i + 1], bx, by))
            Py_RETURN_NOTIMPLEMENTED;
        if ((ay > y) != (by > y) && x < ax + (bx - ax) * (y - ay) / (by - ay))
            inside = !inside;
        ax = bx;
        ay = by;
    }
    return PyBool_FromLong(inside);
}

PyObject *groups(PyObject *, PyObject *args) {
    PyObject *rows, *distance;
    if (!PyArg_ParseTuple(args, "O!O", &PyList_Type, &rows, &distance))
        return nullptr;
    try {
        Py_ssize_t n = PyList_GET_SIZE(rows);
        std::vector<Road> roads(n);
        Forest forest(n);
        for (Py_ssize_t i = 0; i < n; i++) {
            Road &r = roads[i];
            PyObject *row = PySequence_GetItem(rows, i);
            if (!row)
                return nullptr;
            int parsed = PyArg_ParseTuple(row, "dddddddd", &r.x, &r.y, &r.u, &r.v, &r.low, &r.high,
                                          &r.width, &r.volume);
            Py_DECREF(row);
            if (!parsed)
                return nullptr;
            // Unusual coordinate ranges use the unbounded Python cell keys.
            for (double v : {r.x, r.y, r.u, r.v, r.low, r.high, r.width})
                if (!(std::abs(v) < 1e6))
                    Py_RETURN_NOTIMPLEMENTED;
            r.left = std::min(r.x, r.u) - r.width / 2;
            r.right = std::max(r.x, r.u) + r.width / 2;
            r.front = std::min(r.y, r.v) - r.width / 2;
            r.back = std::max(r.y, r.v) + r.width / 2;
            r.stroke = i;
            if (i && roads[i - 1].u == r.x && roads[i - 1].v == r.y &&
                roads[i - 1].low <= r.high + Z_CONTACT && roads[i - 1].high >= r.low - Z_CONTACT) {
                r.stroke = roads[i - 1].stroke;
                forest.parent[i] = r.stroke;
                --forest.count;
            }
        }
        struct StrokeBucket {
            Py_ssize_t stroke;
            std::vector<Py_ssize_t> roads;
        };
        std::unordered_map<Cell, std::vector<StrokeBucket>, Hash> cells;
        std::vector<Py_ssize_t> seen(n, -1);
        for (Py_ssize_t i = 0; i < n && forest.count > 1; ++i) {
            const Road &r = roads[i];
            int parts =
                r.x == r.u || r.y == r.v
                    ? 1
                    : std::max(1, int(std::ceil(std::max(std::abs(r.u - r.x), std::abs(r.v - r.y)) /
                                                3)));
            Py_ssize_t current = forest.root(i);
            for (int k = 0; k < parts; ++k) {
                double x = r.x + (r.u - r.x) * k / parts, u = r.x + (r.u - r.x) * (k + 1) / parts;
                double y = r.y + (r.v - r.y) * k / parts, v = r.y + (r.v - r.y) * (k + 1) / parts;
                for (int cx = int(std::floor((std::min(x, u) - r.width / 2) / 3));
                     cx <= std::floor((std::max(x, u) + r.width / 2) / 3); ++cx)
                    for (int cy = int(std::floor((std::min(y, v) - r.width / 2) / 3));
                         cy <= std::floor((std::max(y, v) + r.width / 2) / 3); ++cy)
                        for (int cz = int(std::floor((r.low - Z_CONTACT) / .4));
                             cz <= std::floor((r.high + Z_CONTACT) / .4); ++cz) {
                            auto &bucket = cells[{cx, cy, cz}];
                            if (!bucket.empty() && bucket.back().roads.back() == i)
                                continue;
                            for (const auto &group : bucket) {
                                auto other = forest.root(group.stroke);
                                if (current == other)
                                    continue;
                                for (auto j : group.roads) {
                                    if (seen[j] == i)
                                        continue;
                                    seen[j] = i;
                                    bool contact = touches(r, roads[j], distance);
                                    if (PyErr_Occurred())
                                        return nullptr;
                                    if (contact) {
                                        forest.parent[current] = other;
                                        current = other;
                                        --forest.count;
                                        break;
                                    }
                                }
                            }
                            if (bucket.empty() || bucket.back().stroke != r.stroke)
                                bucket.push_back({r.stroke, {}});
                            bucket.back().roads.push_back(i);
                        }
            }
        }
        PyObject *result = PyList_New(n);
        if (!result)
            return nullptr;
        for (Py_ssize_t i = 0; i < n; ++i) {
            PyObject *id = PyLong_FromSsize_t(forest.root(i));
            if (!id) {
                Py_DECREF(result);
                return nullptr;
            }
            PyList_SET_ITEM(result, i, id);
        }
        return result;
    } catch (const std::bad_alloc &) {
        return PyErr_NoMemory();
    }
}
} // namespace
static PyMethodDef methods[] = {{"groups", groups, METH_VARARGS, "Road contact components."},
                                {"inside_ring", inside_ring, METH_VARARGS, "Test polygon containment."},
                                {nullptr}};
static PyModuleDef module = {PyModuleDef_HEAD_INIT, "_contacts", nullptr, -1, methods};
PyMODINIT_FUNC PyInit__contacts() { return PyModule_Create(&module); }
