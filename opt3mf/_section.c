#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <math.h>
#include <stdint.h>

/* Integrate one connected component in road order. Each slab holds its area
   and two sets of first/second moments and extrema in part coordinates. */
static PyObject *integrate(PyObject *self, PyObject *args) {
    PyObject *group;
    int axis, depth[2];
    double start, step;
    Py_buffer areas, moments;
    if (!PyArg_ParseTuple(args, "O!iiiddw*w*", &PyList_Type, &group, &axis, &depth[0], &depth[1],
                          &start, &step, &areas, &moments))
        return NULL;
    Py_ssize_t count = areas.len / sizeof(double);
    if ((uintptr_t)areas.buf % sizeof(double) || (uintptr_t)moments.buf % sizeof(double) ||
        areas.itemsize != sizeof(double) || moments.itemsize != sizeof(double) ||
        areas.len % sizeof(double) || moments.len / 10 != areas.len || moments.len % 10 ||
        axis < 0 || axis > 2 || depth[0] < 0 || depth[0] > 2 || depth[1] < 0 || depth[1] > 2 ||
        !isfinite(start) || !(step > 0) || !isfinite(step)) {
        PyErr_SetString(PyExc_ValueError, "invalid section integration arguments");
        goto done;
    }
    double *area_bins = areas.buf, *moment_bins = moments.buf;
    for (Py_ssize_t i = 0; i < PyList_GET_SIZE(group); i++) {
        double first[3], last[3], extent[3], inertia[3], volume;
        PyObject *road = PySequence_GetItem(group, i);
        if (!road)
            goto done;
        int parsed =
            PyArg_ParseTuple(road, "(ddd)(ddd)d(ddd)(ddd)", &first[0], &first[1], &first[2],
                             &last[0], &last[1], &last[2], &volume, &extent[0], &extent[1],
                             &extent[2], &inertia[0], &inertia[1], &inertia[2]);
        Py_DECREF(road);
        if (!parsed)
            goto done;
        double *p = first, *q = last;
        if (p[axis] > q[axis]) {
            p = last;
            q = first;
        }
        double left = p[axis] - extent[axis], right = q[axis] + extent[axis];
        double span = right - left;
        if (span <= 0 || right <= start || left >= start + step * count)
            continue;
        double lo = floor((left - start) / step), hi = ceil((right - start) / step);
        if (!isfinite(lo) || !isfinite(hi)) {
            PyErr_SetString(PyExc_ValueError, "nonfinite section limits");
            goto done;
        }
        Py_ssize_t begin = (Py_ssize_t)fmin(count, fmax(0, lo));
        Py_ssize_t end = (Py_ssize_t)fmin(count, fmax(0, hi));
        for (Py_ssize_t j = begin; j < end; j++) {
            double a = fmax(0, (start + j * step - left) / span);
            double b = fmin(1, (start + (j + 1) * step - left) / span);
            double area = volume * (b - a) / step;
            if (area <= 0)
                continue;
            area_bins[j] += area;
            for (int k = 0; k < 2; k++) {
                int d = depth[k];
                double u = p[d] + a * (q[d] - p[d]), v = p[d] + b * (q[d] - p[d]);
                double *m = moment_bins + (k * count + j) * 5;
                m[0] += area;
                m[1] += area * (u + v) / 2;
                m[2] += area * ((u * u + u * v + v * v) / 3 + inertia[d]);
                m[3] = fmin(m[3], fmin(u - extent[d], v - extent[d]));
                m[4] = fmax(m[4], fmax(u + extent[d], v + extent[d]));
            }
        }
    }
done:
    PyBuffer_Release(&moments);
    PyBuffer_Release(&areas);
    if (PyErr_Occurred())
        return NULL;
    Py_RETURN_NONE;
}

static PyMethodDef methods[] = {
    {"integrate", integrate, METH_VARARGS, "Integrate road sections into slab moments."},
    {NULL, NULL, 0, NULL}};
static struct PyModuleDef module = {PyModuleDef_HEAD_INIT, "_section", NULL, -1, methods};
PyMODINIT_FUNC PyInit__section(void) { return PyModule_Create(&module); }
