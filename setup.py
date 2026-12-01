import sys

from Cython.Build import cythonize
from setuptools import Extension, setup

strict_fp = ["/fp:strict"] if sys.platform == "win32" else ["-ffp-contract=off"]
cpp17 = "/std:c++17" if sys.platform == "win32" else "-std=c++17"
accelerators = cythonize(
    [Extension(f"opt3mf.{name}", [f"opt3mf/{name}.py"], extra_compile_args=strict_fp)
     for name in ("gcode", "section_scoring", "quality", "geometry_checks")],
    build_dir="build/cython",
    compiler_directives={"language_level": 3, "annotation_typing": False, "infer_types": False},
)
# Set this after translation because Cython replaces the Extension objects.
for extension in accelerators:
    extension.optional = True

setup(ext_modules=[
    *accelerators,
    Extension("opt3mf._section", ["opt3mf/_section.c"], optional=True, extra_compile_args=strict_fp),
    Extension("opt3mf._contacts", ["opt3mf/_contacts.cpp"], optional=True, extra_compile_args=[*strict_fp, cpp17]),
])
