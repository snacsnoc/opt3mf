import sys

from Cython.Build import cythonize
from setuptools import Extension, setup

strict_fp = ["/fp:strict"] if sys.platform == "win32" else ["-ffp-contract=off"]
cpp17 = "/std:c++17" if sys.platform == "win32" else "-std=c++17"
replay = Extension("opt3mf.gcode", ["opt3mf/gcode.py"], extra_compile_args=strict_fp)
scoring = Extension("opt3mf.section_scoring", ["opt3mf/section_scoring.py"], extra_compile_args=strict_fp)
quality = Extension("opt3mf.quality", ["opt3mf/quality.py"], extra_compile_args=strict_fp)
geometry = Extension("opt3mf.geometry_checks", ["opt3mf/geometry_checks.py"], extra_compile_args=strict_fp)
replay, scoring, quality, geometry = cythonize(
    [replay, scoring, quality, geometry],
    build_dir="build/cython",
    compiler_directives={"language_level": 3, "annotation_typing": False, "infer_types": False},
)
# Cython creates a new Extension when it translates the Python source.
replay.optional = True
scoring.optional = True
quality.optional = True
geometry.optional = True
setup(ext_modules=[
    replay, scoring, quality, geometry,
    Extension("opt3mf._section", ["opt3mf/_section.c"], optional=True, extra_compile_args=strict_fp),
    Extension("opt3mf._contacts", ["opt3mf/_contacts.cpp"], optional=True, extra_compile_args=[*strict_fp, cpp17]),
])
