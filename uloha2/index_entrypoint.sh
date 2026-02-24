#!/bin/sh
set -e

uv run python manage.py migrate --noinput
echo "Indexing documents..."
uv run python manage.py build_index
echo "Indexing complete."
