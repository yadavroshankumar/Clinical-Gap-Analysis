# clinical_rag/tests/run_tests.py
import os
import sys
import pytest
import argparse
import logging
from pathlib import Path

# Ensure the clinical_rag module is in the path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


def main():
    """Run tests for the Clinical Guidelines RAG system"""
    parser = argparse.ArgumentParser(description='Run tests for Clinical Guidelines RAG')
    parser.add_argument(
        '--test-type',
        choices=['unit', 'integration', 'all'],
        default='all',
        help='Type of tests to run'
    )
    parser.add_argument(
        '--component',
        choices=['document', 'vector', 'retrieval', 'gap', 'api', 'all'],
        default='all',
        help='Component to test'
    )
    parser.add_argument('--verbose', '-v', action='store_true', help='Verbose output')

    args = parser.parse_args()

    # Configure test verbosity
    verbosity = 2 if args.verbose else 1

    # Determine test files to run
    test_files = []

    if args.component == 'all':
        if args.test_type == 'unit' or args.test_type == 'all':
            test_files.extend([
                'test_document_processor.py',
                'test_vector_store.py',
                'test_retrieval_engine.py',
                'test_gap_analysis.py'
            ])

        if args.test_type == 'integration' or args.test_type == 'all':
            test_files.append('test_api.py')
    else:
        component_mapping = {
            'document': 'test_document_processor.py',
            'vector': 'test_vector_store.py',
            'retrieval': 'test_retrieval_engine.py',
            'gap': 'test_gap_analysis.py',
            'api': 'test_api.py'
        }

        test_files.append(component_mapping[args.component])

    # Run the tests
    print(f"Running {args.test_type} tests for {args.component} components...")

    # Get the directory of this script
    tests_dir = os.path.dirname(os.path.abspath(__file__))

    # Create full paths to test files
    test_paths = [os.path.join(tests_dir, file) for file in test_files]

    # Run the tests with pytest
    exit_code = pytest.main(['-xvs'] + test_paths)

    return exit_code


if __name__ == "__main__":
    sys.exit(main())
