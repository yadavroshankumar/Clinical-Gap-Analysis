# setup.py
from setuptools import setup, find_packages

setup(
    name="clinical_rag",
    version="1.0.0",
    packages=find_packages(),
    install_requires=[
        "llama-index>=0.10.11",
        "langchain>=0.2.0",
        "langchain-community>=0.2.0",
        "fastapi>=0.110.0",
        "uvicorn>=0.27.1",
        "chromadb>=0.4.22",
        "streamlit>=1.31.0",
        "unstructured>=0.11.8",
        "pdf2image>=1.17.0",
        "pymupdf>=1.23.21",
        "beautifulsoup4>=4.12.2",
        "spacy>=3.7.2",
        "pandas>=2.2.0",
        "numpy>=1.26.3",
        "httpx>=0.26.0",
        "pydantic>=2.5.3",
        "python-dotenv>=1.0.0",
        "pytest>=7.4.3",
        "python-multipart>=0.0.6",
    ],
    extras_require={
        "dev": [
            "black",
            "isort",
            "mypy",
            "pytest",
            "pytest-cov",
        ],
    },
    entry_points={
        "console_scripts": [
            "clinical-rag=clinical_rag.main:main",
        ],
    },
    python_requires=">=3.8",
    description="A RAG-based system for clinical guidelines",
    author="Roshan Kumar Yadav",
    author_email="yadavroshankumar950@gmail.com",
    url="https://github.com/yourusernameyadavroshankumar/clinical_rag",
)
