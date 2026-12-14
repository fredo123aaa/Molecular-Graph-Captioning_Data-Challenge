"""Validate changed tracked code without importing/executing project modules."""
import argparse
import ast
import json
from pathlib import Path
import subprocess


def git(*args):
    return subprocess.check_output(['git', *args], text=True)


def changed_files(base, head):
    if base and set(base) != {'0'}:
        # Validate commit IDs before passing them as revisions.
        for revision in (base, head):
            if len(revision) != 40 or any(c not in '0123456789abcdef' for c in revision.lower()):
                raise ValueError('Expected a full commit SHA')
        return git('diff', '--name-only', '--diff-filter=ACMR', '-z', base, head).split('\0')
    return git('ls-files', '-z').split('\0')


def validate_file(path):
    if path.suffix == '.py':
        ast.parse(path.read_text(encoding='utf-8-sig'), filename=str(path))
        return 'python'
    if path.suffix == '.ipynb':
        notebook = json.loads(path.read_text(encoding='utf-8'))
        if notebook.get('nbformat') != 4 or not isinstance(notebook.get('cells'), list):
            raise ValueError('Expected a version-4 notebook with cells')
        from IPython.core.inputtransformer2 import TransformerManager
        transformer = TransformerManager()
        for i, cell in enumerate(notebook['cells']):
            if cell.get('cell_type') != 'code':
                continue
            source = cell.get('source', [])
            source = source if isinstance(source, str) else ''.join(source)
            # Parse transformed notebook magics/shell commands; never execute them.
            ast.parse(transformer.transform_cell(source), filename=f'{path}:cell-{i}')
        return 'notebook'
    if path.suffix == '.json':
        json.loads(path.read_text(encoding='utf-8-sig'))
        return 'json'
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--base', default='')
    parser.add_argument('--head', default='')
    args = parser.parse_args()
    failures = []
    checked = 0
    for name in changed_files(args.base, args.head):
        path = Path(name)
        if not name or not path.is_file() or path.is_symlink():
            continue
        try:
            checked += validate_file(path) is not None
        except (SyntaxError, ValueError, UnicodeError) as error:
            # Do not print source lines or values: they may contain secrets.
            line = getattr(error, 'lineno', None)
            failures.append(f'{name}: {type(error).__name__}' + (f' at line {line}' if line else ''))
    print(f'Validated {checked} changed Python/notebook/JSON files without executing project code.')
    for failure in failures:
        print(failure)
    if failures:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
