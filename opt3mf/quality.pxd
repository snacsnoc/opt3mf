cimport cython
from libc.math cimport floor

cdef inline object _cell_index(double value):
    return int(floor(value))


@cython.locals(vx=double, vy=double, l2=double, t=double)
cpdef double _point_segment(double px, double py, double x0, double y0, double x1, double y1) except *

cdef class _Grid:
    cdef public object a, widths, x0, y0, x1, y1
    cdef public dict cells
    cdef public double radius

    @cython.locals(size=double, width=double, x0=double, y0=double, x1=double, y1=double,
                   slope=double, entry_y=double, exit_y=double, cells=dict)
    cpdef void add(self, Py_ssize_t i) except *

    @cython.locals(size=double, best=double, bx=double, by=double, edge=double, x0=double, y0=double,
                   vx=double, vy=double, l2=double, t=double, qx=double, qy=double, d=double)
    cpdef object nearest(self, double px, double py, double reach)

    @cython.locals(size=double, x0=double, y0=double, vx=double, vy=double, l2=double, t=double,
                   ex=double, ey=double, r2=double)
    cpdef bint within(self, double px, double py, double r) except *

    @cython.locals(size=double, half_width=double, radius=double)
    cpdef bint occupied(self, double px, double py, double overlap=*) except *
