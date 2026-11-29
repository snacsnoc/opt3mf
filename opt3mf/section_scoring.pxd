# Keep per-road coordinate and inertia calculations in double precision.
cimport cython

@cython.locals(i=Py_ssize_t, x=double, y=double, u=double, v=double, volume=double,
               p_z=double, q_z=double, h=double, length=double, w=double, nx=double, ny=double)
cdef object _project_roads(list roads, list center_heights, contacts, rotation, offset)

cdef bint _spans_fixtures(list group, int axis, double start, double end) except *
