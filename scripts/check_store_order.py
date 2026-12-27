#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

"""Check the reviewed Blackhole L1 read-backs in their source context."""

import argparse
import re
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
COMMENTS = re.compile(r'//[^\n]*|/\*.*?\*/', re.S)


def normalized(source):
    return ' '.join(COMMENTS.sub('', source).split())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=HERE.parent)
    parser.add_argument('--sends-only', action='store_true')
    args = parser.parse_args()

    sources = {}
    occurrences = Counter()
    checked = {'send': 0, 'push': 0}
    errors = []
    for row in (HERE / 'store_order_sites.tsv').read_text().splitlines():
        if row.startswith('#') or not row:
            continue
        kind, path, context = row.split('\t')
        phase = kind.removeprefix('rel-')
        if args.sends_only and phase == 'push':
            continue
        file = args.root / path
        if kind.startswith('rel-') and not (args.root / 'tensix_kernels/__init__.py').is_file():
            continue
        if path not in sources:
            sources[path] = normalized(file.read_text()) if file.is_file() else ''
        snippet = normalized(context)
        occurrences[path, snippet] += 1
        if sources[path].count(snippet) < occurrences[path, snippet]:
            errors.append(f'{path}: missing {phase} read-back in context: {context}')
        checked[phase] += 1

    helper = args.root / 'common/kernels/store_done.h'
    text = normalized(helper.read_text()) if helper.is_file() else ''
    for required in (
        '__attribute__((always_inline))',
        'const volatile uint32_t*',
        'asm volatile("addi zero, %0, 0" :: "r"(value) : "memory");',
    ):
        if required not in text:
            errors.append(f'common/kernels/store_done.h: missing {required}')
    if checked['push']:
        for required in (
            '#ifdef TK_ENABLE_CB_STORE_READBACK',
            '#define TK_CB_STORE_DONE(last_word) ::tk::store_done(last_word)',
        ):
            if required not in text:
                errors.append(f'common/kernels/store_done.h: missing {required}')
    if errors:
        print('\n'.join(errors))
        print(f'store ordering: {len(errors)} failures')
        return 1
    print(f"store ordering: {checked['send']} send and {checked['push']} CB read-back sites checked")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
