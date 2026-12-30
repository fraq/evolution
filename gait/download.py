"""Download and validate the pinned, publicly accessible inputs."""

import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

DIRECTORY = Path(__file__).resolve().parent
DEFAULT_DATA = DIRECTORY.parent / '.local' / 'gait'
SOURCE = json.loads((DIRECTORY / 'source.json').read_text(encoding='utf-8'))


def verify(path, item):
    if not path.is_file() or path.stat().st_size != item['size']:
        return False
    algorithm, expected = ('sha256', item['sha256']) if 'sha256' in item else ('md5', item['computed_md5'])
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, algorithm).hexdigest() == expected


def checked_inputs(directory):
    for item in [*SOURCE['files'], SOURCE['alignment_file']]:
        path = directory / item['name']
        if not verify(path, item):
            raise ValueError(f'Отсутствует или повреждён файл {path}. Запустите python gait/download.py.')
    return [directory / item['name'] for item in SOURCE['files']]


def download(directory):
    directory.mkdir(parents=True, exist_ok=True)
    for item in [*SOURCE['files'], SOURCE['alignment_file']]:
        path = directory / item['name']
        if verify(path, item):
            print(f'Проверен {path.name}', flush=True)
            continue
        temporary = path.with_suffix('.part')
        print(f'Загрузка {path.name}', flush=True)
        size = 0
        with urlopen(item['download_url'], timeout=60) as response, temporary.open('wb') as stream:
            while block := response.read(1024 * 1024):
                size += len(block)
                if size > item['size']:
                    raise ValueError(f'Превышен ожидаемый размер {path.name}')
                stream.write(block)
        if not verify(temporary, item):
            raise ValueError(f'Не совпадает размер или контрольная сумма {path.name}')
        temporary.replace(path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=DEFAULT_DATA)
    args = parser.parse_args()
    download(args.data)
