# Contributing to Federated Learning Simulation

Thank you for your interest in contributing to this federated learning simulation project! This document provides guidelines for contributing to the project.

## 🚀 Getting Started

### Prerequisites

- Python 3.8 or higher
- Git
- Basic understanding of federated learning concepts

### Development Setup

1. **Fork and clone the repository**
   ```bash
   git clone https://github.com/your-username/federated-learning-simulation.git
   cd federated-learning-simulation
   ```

2. **Create a virtual environment**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Install development dependencies**
   ```bash
   pip install pytest pytest-cov black flake8 mypy
   ```

## 🧪 Testing

### Running Tests

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=src

# Run specific test file
pytest tests/test_federated_learning.py

# Run performance tests
pytest tests/test_performance.py
```

### Writing Tests

- Place tests in the `tests/` directory
- Use descriptive test names
- Test both success and failure cases
- Include docstrings for test functions
- Use fixtures for common test data

Example:
```python
def test_model_forward_pass():
    """Test that model forward pass produces correct output shape."""
    model = CNNModel()
    x = torch.randn(1, 1, 28, 28)
    output = model(x)
    assert output.shape == (1, 10)
```

## 📝 Code Style

### Formatting

We use `black` for code formatting:

```bash
black src/ tests/
```

### Linting

We use `flake8` for linting:

```bash
flake8 src/ tests/
```

### Type Checking

We use `mypy` for type checking:

```bash
mypy src/
```

### Code Style Guidelines

- Use descriptive variable and function names
- Add docstrings to all public functions and classes
- Keep functions focused and small
- Use type hints where appropriate
- Follow PEP 8 style guidelines

## 🔧 Development Workflow

### Branching Strategy

1. Create a feature branch from `main`
   ```bash
   git checkout -b feature/your-feature-name
   ```

2. Make your changes
3. Add tests for new functionality
4. Ensure all tests pass
5. Run code formatting and linting
6. Commit your changes with descriptive messages
7. Push to your fork
8. Create a pull request

### Commit Messages

Use clear, descriptive commit messages:

```
feat: add differential privacy support
fix: resolve aggregation bug with large models
docs: update README with new features
test: add performance benchmarks
```

### Pull Request Process

1. **Create a pull request** with a clear title and description
2. **Link any related issues** using keywords like "Fixes #123"
3. **Ensure CI passes** - all tests must pass
4. **Request review** from maintainers
5. **Address feedback** and make requested changes
6. **Squash commits** if requested

## 🎯 Areas for Contribution

### High Priority

- **New aggregation algorithms** (FedProx, FedNova, etc.)
- **Advanced privacy techniques** (homomorphic encryption, secure aggregation)
- **Communication efficiency** (gradient compression, quantization)
- **Non-IID data handling** (improved data partitioning strategies)
- **Model heterogeneity** (different architectures per client)

### Medium Priority

- **Additional datasets** (CIFAR-10, Fashion-MNIST, etc.)
- **More model architectures** (ResNet, Transformer, etc.)
- **Dashboard improvements** (more visualizations, real-time updates)
- **Configuration enhancements** (more options, validation)
- **Performance optimizations**

### Low Priority

- **Documentation improvements**
- **Code refactoring**
- **Test coverage improvements**
- **CI/CD enhancements**

## 🐛 Bug Reports

When reporting bugs, please include:

1. **Clear description** of the issue
2. **Steps to reproduce** the problem
3. **Expected vs actual behavior**
4. **Environment details** (OS, Python version, etc.)
5. **Error messages** and stack traces
6. **Minimal code example** if applicable

## 💡 Feature Requests

When requesting features, please include:

1. **Clear description** of the feature
2. **Use case** and motivation
3. **Proposed implementation** (if you have ideas)
4. **Potential challenges** or considerations

## 📚 Documentation

### Code Documentation

- Use Google-style docstrings
- Include type hints
- Document complex algorithms
- Provide usage examples

### User Documentation

- Keep README up to date
- Add examples for new features
- Document configuration options
- Include troubleshooting guides

## 🔒 Security

If you discover a security vulnerability:

1. **Do not** open a public issue
2. **Email** the maintainers directly
3. **Include** detailed information about the vulnerability
4. **Wait** for acknowledgment before public disclosure

## 📞 Getting Help

- **GitHub Issues**: For bugs and feature requests
- **Discussions**: For questions and general discussion
- **Email**: For security issues or private matters

## 🏆 Recognition

Contributors will be recognized in:

- **README.md** contributors section
- **Release notes** for significant contributions
- **GitHub** contributor statistics

## 📋 Checklist for Contributors

Before submitting a pull request, ensure:

- [ ] Code follows style guidelines
- [ ] All tests pass
- [ ] New features have tests
- [ ] Documentation is updated
- [ ] Commit messages are clear
- [ ] Branch is up to date with main
- [ ] Pull request description is complete

Thank you for contributing to the federated learning simulation project! 🎉
