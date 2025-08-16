        # LangExtract Outlines Provider

A provider plugin for LangExtract that supports Outlines models.

## Installation

```bash
uv add langextract-outlines
```

For development:
```bash
uv sync
```

## Supported Model IDs

- `outlines*`: Models matching pattern ^outlines

## Environment Variables

- `OUTLINES_API_KEY`: API key for authentication

## Usage

```python
import langextract as lx

result = lx.extract(
    text="Your document here",
    model_id="outlines-model",
    prompt_description="Extract entities",
    examples=[...]
)
```

## Development

1. Install dependencies: `uv sync`
2. Run tests: `uv run python test_plugin.py`
3. Build package: `uv build`
4. Publish to PyPI: `uv publish`

## License

Apache License 2.0
