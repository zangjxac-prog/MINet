"""
MINet1.0 Setup Script
"""

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

with open("requirements.txt", "r", encoding="utf-8") as fh:
    requirements = [line.strip() for line in fh if line.strip() and not line.startswith("#")]

setup(
    name="minet1-0",
    version="1.0.0",
    author="Your Name",
    author_email="your.email@example.com",
    description="MINet1.0: Multi-view Interaction Network with Enhanced Features",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/minet1-0",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Bio-Informatics",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
    python_requires=">=3.8",
    install_requires=requirements,
    extras_require={
        "dev": [
            "pytest>=6.0",
            "pytest-cov>=2.0",
            "black>=21.0",
            "flake8>=3.8",
            "mypy>=0.900",
        ],
        "docs": [
            "sphinx>=4.0",
            "sphinx-rtd-theme>=1.0",
            "sphinxcontrib-napoleon>=0.7",
        ],
    },
    entry_points={
        "console_scripts": [
            "minet=minet.CLI.minet_cli:main",
        ],
    },
    include_package_data=True,
    package_data={
        "minet": ["configs/*.yaml", "examples/*.py"],
    },
    keywords="microbiome, deep learning, transformer, attention, machine learning",
    project_urls={
        "Bug Reports": "https://github.com/yourusername/minet1-0/issues",
        "Source": "https://github.com/yourusername/minet1-0",
        "Documentation": "https://minet1-0.readthedocs.io/",
    },
)