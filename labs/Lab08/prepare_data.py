"""Download the authors' published abstract annotations for Lab 08."""
import json
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

DATA = Path(__file__).resolve().parent / 'data'
COMMIT = 'e961ec8ddfb7d1fa59d5b51460ea3cddea3929a1'
URL = ('https://codeload.github.com/Crowd-AI-Lab/'
       'If-In-A-Crowdsourced-Data-Annotation-Pipeline-A-GPT-4-Dataset/zip/' + COMMIT)


def main():
    DATA.mkdir(exist_ok=True)
    archive = DATA / 'source.zip'
    if not archive.exists():
        print('Downloading the authors’ dataset...')
        with urlopen(URL, timeout=60) as response:
            contents = response.read()
        temp = archive.with_suffix('.tmp')
        temp.write_bytes(contents)
        temp.replace(archive)
    else:
        print('Using cached source archive.')
    rows = []
    with ZipFile(archive) as source:
        paths = sorted(name for name in source.namelist()
                       if '/data/annotated-data/' in name and name.endswith('.json'))
        if len(paths) != 200:
            raise ValueError(f'Expected 200 abstract files, found {len(paths)}.')
        for path in paths:
            doc = json.loads(source.read(path))
            for segment_id, segment in doc['sentence_segment'].items():
                labels = segment['label']
                rows.append({'item_id': f"{doc['paper_id']}:{segment_id}",
                             'paper_id': doc['paper_id'], 'cord_uid': doc['cord_uid'],
                             'text': segment['segment'], 'reference': labels['bio-expert'],
                             'crowd': labels['basic']})
    if len({row['item_id'] for row in rows}) != len(rows):
        raise ValueError('The source contains duplicated abstract/segment IDs.')
    output = DATA / 'segments.jsonl'
    output.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows), encoding='utf-8')
    print(f'Prepared {len(rows)} segments from {len(paths)} abstracts: {output}')


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        raise SystemExit(f'Could not prepare Lab 08 data: {error}') from error
