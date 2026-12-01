#!/usr/bin/env python3
"""Generate synthetic BANKING77 messages from the nine course intent definitions.

From the repository root, for example:
    python labs/Lab08/synthetic/data_generator.py --mode basic --dry-run
    python labs/Lab08/synthetic/data_generator.py --provider kiconnect --mode guided

Install the OpenAI SDK with ``python -m pip install openai``. Provider credentials
and default models are read from this directory's .env or the environment.
Generation uses provider-default sampling settings; it is not deterministic.
"""

import argparse
import csv
from collections import Counter
import importlib
import json
import os
from pathlib import Path
import re
import shlex
import sys
import tempfile

HERE = Path(__file__).resolve().parent
MODES = ('basic', 'guided', 'boundary')
PROVIDERS = ('kiconnect', 'openai', 'gemini')
ATTEMPTS = 3
SCHEMA = {
    'type': 'object', 'additionalProperties': False, 'required': ['examples'],
    'properties': {'examples': {'type': 'array', 'items': {
        'type': 'object', 'additionalProperties': False,
        'required': ['text', 'case_id'],
        'properties': {'text': {'type': 'string'},
                       'case_id': {'type': ['string', 'null']}},
    }}},
}


def load_environment(path=HERE / '.env'):
    """Read simple KEY=VALUE lines; existing environment variables take priority."""
    if not path.exists():
        return
    for number, raw in enumerate(path.read_text(encoding='utf-8').splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith('#'):
            continue
        if line.startswith('export '):
            line = line[7:].lstrip()
        if '=' not in line:
            raise ValueError(f'Invalid .env entry on line {number}.')
        key, value = line.split('=', 1)
        key = key.strip()
        if not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', key):
            raise ValueError(f'Invalid .env variable name on line {number}.')
        value = value.strip()
        if value.startswith(('"', "'")):
            try:
                parts = shlex.split(value, comments=True, posix=True)
            except ValueError as error:
                raise ValueError(f'Invalid quoting in .env on line {number}.') from error
            if len(parts) != 1:
                raise ValueError(f'Invalid quoted value in .env on line {number}.')
            value = parts[0]
        else:
            value = re.split(r'\s+#', value, maxsplit=1)[0].rstrip()
        os.environ.setdefault(key, value)


def load_labels():
    labels = json.loads((HERE / 'labels.json').read_text(encoding='utf-8'))
    if not isinstance(labels, dict) or len(labels) != 9:
        raise ValueError('labels.json must contain the nine course intents.')
    for label, info in labels.items():
        if not info.get('description') or not info.get('boundary_guidance') or len(info.get('cases', [])) != 4:
            raise ValueError(f'Incomplete intent specification for {label}.')
        ids = [case_id(case['name']) for case in info['cases']]
        if len(set(ids)) != 4 or not all(ids):
            raise ValueError(f'Case names for {label} must yield four unique identifiers.')
    return labels


def case_id(name):
    return re.sub(r'[^a-z0-9]+', '_', name.lower()).strip('_')


def case_quotas(cases, total):
    quotient, remainder = divmod(total, len(cases))
    return {case_id(case['name']): quotient + (i < remainder) for i, case in enumerate(cases)}


def render(template, values):
    for key, value in values.items():
        template = template.replace('{{' + key + '}}', str(value))
    unresolved = re.findall(r'{{\s*[^{}]+\s*}}', template)
    if unresolved:
        raise ValueError(f'Unresolved prompt placeholders: {", ".join(unresolved)}')
    return template


def make_prompts(label, info, mode, count):
    common = (HERE / 'prompt-common.md').read_text(encoding='utf-8')
    template = (HERE / f'prompt-{mode}.md').read_text(encoding='utf-8')
    values = {'n_examples': count, 'label': label, 'description': info['description']}
    quotas = {}
    if mode in ('guided', 'boundary'):
        values['boundary_guidance'] = info['boundary_guidance']
    if mode == 'guided':
        quotas = case_quotas(info['cases'], count)
        values['cases_with_counts'] = '\n'.join(
            f"- {case_id(case['name'])} — {case['name']}: {quotas[case_id(case['name'])]} examples. {case['guidance']}"
            for case in info['cases']
        )
    return render(common, {}), render(template, values), quotas


def validate_response(content, count, mode, quotas):
    try:
        result = json.loads(content)
    except (TypeError, json.JSONDecodeError) as error:
        raise ValueError('Response is not valid JSON.') from error
    if not isinstance(result, dict) or not isinstance(result.get('examples'), list):
        raise ValueError('Response must contain an examples array.')
    examples = result['examples']
    if len(examples) != count:
        raise ValueError(f'Expected {count} examples; received {len(examples)}.')
    clean, seen, observed = [], set(), Counter()
    for index, example in enumerate(examples, 1):
        if not isinstance(example, dict) or not isinstance(example.get('text'), str) or not example['text'].strip():
            raise ValueError(f'Example {index} must have nonempty text.')
        if 'case_id' not in example:
            raise ValueError(f'Example {index} is missing case_id.')
        text = example['text'].strip()
        normalized = ' '.join(text.split()).casefold()
        if normalized in seen:
            raise ValueError(f'Example {index} duplicates another message.')
        seen.add(normalized)
        case = example['case_id']
        if mode == 'guided':
            if not isinstance(case, str) or case not in quotas:
                raise ValueError(f'Example {index} has an invalid scenario identifier.')
            observed[case] += 1
        elif case is not None:
            raise ValueError(f'Example {index} must have a null case_id in {mode} mode.')
        clean.append({'text': text, 'case_id': case})
    if mode == 'guided' and any(observed[key] != expected for key, expected in quotas.items()):
        raise ValueError(f'Scenario quotas not met: expected {quotas}, received {dict(observed)}.')
    return clean


def write_csv(path, rows, overwrite=False):
    """Publish only complete batches; exclusive linking prevents accidental overwrite."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', newline='',
                                         dir=path.parent, delete=False) as stream:
            temp = Path(stream.name)
            writer = csv.DictWriter(stream, fieldnames=['text', 'label', 'case'])
            writer.writeheader()
            writer.writerows(rows)
        if overwrite:
            os.replace(temp, path)
        else:
            os.link(temp, path)  # Atomic and fails if the destination already exists.
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--provider', choices=PROVIDERS, default='kiconnect')
    parser.add_argument('--model', help='Override the selected provider’s configured model')
    parser.add_argument('--mode', choices=(*MODES, 'all'), default='all')
    parser.add_argument('--n-per-class', type=int, default=20)
    parser.add_argument('--output-dir', type=Path, default=HERE / 'output')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--label', help='Generate only this intent')
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args(argv)
    if args.n_per_class < 1:
        parser.error('--n-per-class must be a positive integer')
    labels = load_labels()
    if args.label and args.label not in labels:
        parser.error(f'Unknown --label {args.label!r}; choose from {", ".join(labels)}')
    selected = [args.label] if args.label else list(labels)
    modes = MODES if args.mode == 'all' else (args.mode,)
    load_environment()
    prefix = args.provider.upper()
    model = args.model or os.getenv(prefix + '_MODEL')
    key = os.getenv(prefix + '_API_KEY')
    if not args.dry_run and not model:
        raise ValueError(f'Set {prefix}_MODEL in {HERE / ".env"} or pass --model.')
    if not args.dry_run and not key:
        raise ValueError(f'Set {prefix}_API_KEY in {HERE / ".env"} or the environment.')
    if not args.dry_run and not args.overwrite:
        existing = [args.output_dir / f'synthetic-{mode}.csv' for mode in modes
                    if (args.output_dir / f'synthetic-{mode}.csv').exists()]
        if existing:
            raise FileExistsError(f'Output already exists: {existing[0]}. Use --overwrite to replace it.')
    print(f'Provider: {args.provider}; model: {model or "(not configured)"}; modes: {", ".join(modes)}; '
          f'labels: {len(selected)}; examples per label: {args.n_per_class}; temperature: provider default')
    provider = None if args.dry_run else importlib.import_module(args.provider + '_client')
    for mode in modes:
        rows = []
        for label in selected:
            system_prompt, user_prompt, quotas = make_prompts(label, labels[label], mode, args.n_per_class)
            if args.dry_run:
                print(f'\n--- {mode} / {label} / system ---\n{system_prompt}\n--- user ---\n{user_prompt}')
                continue
            print(f'{args.provider} / {model} / {mode} / {label}: requesting {args.n_per_class} examples', flush=True)
            for attempt in range(1, ATTEMPTS + 1):
                try:
                    content = provider.generate(key, model, system_prompt, user_prompt, SCHEMA)
                    examples = validate_response(content, args.n_per_class, mode, quotas)
                    break
                except ValueError as error:
                    print(f'Attempt {attempt}/{ATTEMPTS}: {error}', file=sys.stderr)
                except Exception as error:
                    # Do not print provider response bodies, prompts, or credentials.
                    status = getattr(error, 'status_code', None)
                    if status in (401, 403):
                        raise RuntimeError(f'{args.provider} denied access (HTTP {status}); check the API key and model permissions.') from error
                    print(f'Attempt {attempt}/{ATTEMPTS}: provider request failed ({type(error).__name__}, HTTP {status}).', file=sys.stderr)
            else:
                raise RuntimeError(f'{mode} / {label} failed validation or provider requests after {ATTEMPTS} attempts.')
            rows.extend({'text': item['text'], 'label': label, 'case': item['case_id'] or ''} for item in examples)
            print(f'Validated {len(examples)} examples.')
        if not args.dry_run:
            path = args.output_dir / f'synthetic-{mode}.csv'
            write_csv(path, rows, overwrite=args.overwrite)
            print(f'Wrote {len(rows)} examples to {path}')


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, RuntimeError, ImportError) as error:
        sys.exit(f'Generation failed: {error}')
