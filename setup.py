from setuptools import setup, find_packages

setup(
    name="oprisk-capital-model",
    version="1.0.0",
    author="GBW007",
    description="Basel BIA / TSA / SMA (Basel IV) operational risk capital model with Monte Carlo simulation",
    long_description=open("README.md").read(),
    long_description_content_type="text/markdown",
    url="https://github.com/GBW007/operational-risk-capital-model",
    packages=find_packages(),
    python_requires=">=3.11",
    install_requires=[
        "numpy>=1.26.0",
        "pandas>=2.1.0",
        "scipy>=1.11.0",
        "matplotlib>=3.8.0",
        "openpyxl>=3.1.2",
    ],
    extras_require={
        "dev": [
            "pytest>=7.4.0",
            "pytest-cov>=4.1.0",
            "jupyter>=1.0.0",
        ]
    },
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Topic :: Office/Business :: Financial",
        "Intended Audience :: Financial and Insurance Industry",
    ],
)
