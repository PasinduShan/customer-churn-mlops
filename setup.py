"""
Customer Churn MLOps Project
Setup configuration
"""

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

with open("requirements.txt", "r", encoding="utf-8") as fh:
    requirements = [line.strip() for line in fh if line.strip() and not line.startswith("#")]

setup(
    name="customer-churn-mlops",
    version="1.0.0",
    author="MLOps Team",
    author_email="mlops@example.com",
    description="A production-grade ML project for customer churn prediction",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/customer-churn-mlops",
    packages=find_packages(),
    classifiers=[
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.9",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
    python_requires=">=3.9",
    install_requires=requirements,
    entry_points={
        "console_scripts": [
            "churn-ingest=src.data_ingestion:load_dataset",
            "churn-preprocess=src.preprocessing:preprocess_pipeline",
            "churn-train=src.train:training_pipeline",
            "churn-evaluate=src.evaluate:evaluation_pipeline",
        ],
    },
)
