"""
AMID - Adaptive Mutual Information Diagnostics
Build script for Cython compilation
"""
import os
import sys
from setuptools import setup, find_packages, Extension
from Cython.Build import cythonize
import numpy as np

# Get the directory containing this setup.py
HERE = os.path.dirname(os.path.abspath(__file__))

# Define the extension modules
ext_modules = [
    Extension(
        "amid._carf",
        ["amid/_carf.pyx"],
        include_dirs=[np.get_include()],
    ),
    Extension(
        "amid._rf_mi",
        ["amid/_rf_mi.pyx"],
        include_dirs=[np.get_include()],
    ),
    Extension(
        "amid._split",
        ["amid/_split.pyx"],
        include_dirs=[np.get_include()],
    ),
    Extension(
        "amid._utils",
        ["amid/_utils.pyx"],
        include_dirs=[np.get_include()],
    ),
    Extension(
        "amid._diagnostics",
        ["amid/_diagnostics.pyx"],
        include_dirs=[np.get_include()],
    ),
    Extension(
        "amid._metrics",
        ["amid/_metrics.pyx"],
        include_dirs=[np.get_include()],
    ),
]

# Cython compiler directives
cython_directives = {
    'language_level': '3',
    'boundscheck': False,
    'wraparound': False,
    'embedsignature': True,
}

setup(
    name="amid",
    version="1.0.0",
    author="AMIF Team",
    author_email="amid@example.com",
    description="Adaptive Mutual Information Framework for ML Diagnostics",
    long_description=open(os.path.join(HERE, "README.md"), encoding="utf-8").read() if os.path.exists(os.path.join(HERE, "README.md")) else "",
    long_description_content_type="text/markdown",
    url="https://github.com/example/amid",
    packages=find_packages(),
    ext_modules=cythonize(
        ext_modules,
        compiler_directives=cython_directives,
        annotate=False,  # Set True to generate HTML annotation files
    ),
    include_dirs=[np.get_include()],
    # Exclude source files from the wheel
    package_data={
        'amid': ['*.pyd', '*.so'],  # Only include compiled files
    },
    exclude_package_data={
        'amid': ['*.pyx', '*.c', '*.h'],  # Exclude source files
    },
    python_requires=">=3.8",
    install_requires=[
        "numpy>=1.20.0",
        "pandas>=1.3.0",
        "scikit-learn>=1.0.0",
        "scipy>=1.7.0",
        "matplotlib>=3.4.0",
    ],
    extras_require={
        "dev": [
            "cython>=0.29.0",
            "pytest>=7.0.0",
        ],
    },
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Programming Language :: Cython",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
    zip_safe=False,
)
