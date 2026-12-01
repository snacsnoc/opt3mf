cimport cython

@cython.locals(a=double, b=double, c=double, slope=double, first=double, last=double,
               below=Py_ssize_t)
cpdef bint _empty_bead_span(list active, double start, double end, double limit) except *

@cython.locals(ax=double, ay=double, bx=double, by=double, u=double,
               p=double, v=double, q=double, reverse=bint, slope=double, dx=double,
               dy=double, norm=double, root=double, step=double, limit=double,
               start=double, end=double, dt=double, t=double, cap=double, half=double,
               lo=double, hi=double, a=double, b=double, n=Py_ssize_t, i=Py_ssize_t)
cpdef list _overlap_strips(double x, double y, double ux, double uy, double length,
                          double radius, list edges, double nozzle)
