"""Build only the pinned solver's Cython/C++ extension in its own tree."""
import sys
from pathlib import Path

import numpy as np
from Cython.Build import cythonize
from setuptools import Distribution, Extension


def build():
    root = Path.cwd()
    folder = root / "pyqed/mps/nonabelian"
    sources = ["_su2_kernel.pyx", "su2_dmrg_engine.cpp",
               "nc_spatial_plan.cpp", "nc_spatial_sweep.cpp"]
    extension = Extension(
        "pyqed.mps.nonabelian._su2_kernel",
        [str(folder / name) for name in sources],
        include_dirs=[np.get_include(), str(folder), str(root / "pyqed/linalg")],
        language="c++",
        extra_compile_args=["-std=c++17", "-O3"],
        extra_link_args=["-framework", "Accelerate"] if sys.platform == "darwin" else ["-ldl"],
    )
    modules = cythonize([extension], build_dir=str(root / "build/cython"),
                        compiler_directives={"language_level": 3})
    dist = Distribution({"name": "gdvr-su2-extension", "ext_modules": modules})
    cmd = dist.get_command_obj("build_ext")
    cmd.inplace = True
    cmd.build_temp = str(root / "build/temp")
    cmd.build_lib = str(root / "build/lib")
    dist.run_command("build_ext")


if __name__ == "__main__":
    build()
