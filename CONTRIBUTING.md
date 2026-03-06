# Contributing to Customer Churn MLOps

Thank you for your interest in contributing! This document provides guidelines and instructions for contributing to this project.

## Code of Conduct

Please be respectful and inclusive in all interactions. We're committed to providing a welcoming and inspiring community for all.

## How to Contribute

### Reporting Bugs

1. Check if the bug has already been reported in Issues
2. If not, create a new issue with:
   - Clear title
   - Description of the bug
   - Steps to reproduce
   - Expected vs actual behavior
   - Environment details (OS, Python version, etc.)

### Proposing Features

1. Open an issue describing the feature
2. Explain use cases and benefits
3. Discuss implementation approach
4. Wait for feedback before starting work

### Pull Requests

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/your-feature`
3. Make your changes
4. Write/update tests
5. Format code: `make format`
6. Run lints: `make lint`
7. Run tests: `make test`
8. Commit with clear messages
9. Push and create a Pull Request

## Development Setup

```bash
# Clone repository
git clone https://github.com/yourusername/customer-churn-mlops.git
cd customer-churn-mlops

# Create virtual environment
python -m venv venv
source venv/bin/activate

# Install dev dependencies
make install-dev

# Run tests
make test
```

## Code Standards

- Follow PEP 8 style guide
- Use type hints for function arguments
- Add docstrings to all modules, classes, and functions
- Write clear, descriptive commit messages
- Keep functions focused and modular

## Testing

- Write tests for new features
- Ensure all tests pass before submitting PR
- Aim for >80% code coverage
- Use pytest for testing

```bash
# Run all tests
pytest tests/ -v --cov=src --cov=api

# Run specific test file
pytest tests/test_pipeline.py -v

# Run with coverage report
pytest --cov=src --cov-report=html
```

## Documentation

- Update README.md for major changes
- Add docstrings to code
- Create/update documentation files
- Include examples in documentation

## Commit Messages

Use clear, descriptive commit messages:

```
Type: Brief description

Detailed explanation of changes and why they were made.

Fixes #123
```

Types: feat, fix, docs, style, refactor, test, chore

## Review Process

1. Open a Pull Request
2. Request reviews from maintainers
3. Address feedback and suggestions
4. Ensure CI/CD checks pass
5. Merge with approval

## License

By contributing, you agree that your contributions will be licensed under the MIT License.

## Questions?

- Open a discussion in Issues
- Contact the maintainers
- Check existing documentation

Thank you for contributing!
