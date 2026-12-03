#!/usr/bin/env python3
"""Public scholarly search and bounded, resumable original-source reading (local copy for the copy-paste prompt).

Searches arXiv, OpenAlex, Crossref and DataCite, finds later papers citing a paper (OpenAlex, then Semantic Scholar),
and reads HTML or PDF sources in ranges. Only public HTTPS endpoints are used; no API key is needed.
Records (reading_receipts.jsonl, reading_cache/) go to ./out in the current folder, or to INSIGHTPRO_READING_OUT.
PDF reading uses pdftotext (poppler-utils) if it is installed.

Usage: python3 tools/web_search.py search "keywords" --source arxiv|openalex|crossref|datacite [--sort date] [--limit 12]
       python3 tools/web_search.py citing "arXiv id, DOI or full title" [--limit 12]
       python3 tools/web_search.py fetch https://... [--start N] [--chars 18000] [--find "Method"]
"""
import argparse
import datetime
import hashlib
import html
from html.parser import HTMLParser
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time
from urllib.parse import urlencode, urlsplit
import xml.etree.ElementTree as ET
from urllib.request import Request, urlopen

OUT = Path(os.environ.get('INSIGHTPRO_READING_OUT', 'out'))   # relative: the current folder's out/
OPENALEX = os.environ.get('INSIGHTPRO_OPENALEX_BASE', 'https://api.openalex.org')
MAX_BYTES = 12_000_000

def sha(raw):
    return hashlib.sha256(raw).hexdigest()

def append(name, row):
    OUT.mkdir(parents=True, exist_ok=True)
    row = dict(at=datetime.datetime.now(datetime.timezone.utc).isoformat(), **row)
    fd = os.open(OUT / name, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
    try:
        os.write(fd, (json.dumps(row, ensure_ascii=False) + '\n').encode())
    finally:
        os.close(fd)

def download(url):
    if urlsplit(url).scheme != 'https' and not url.startswith(OPENALEX + '/'):
        raise ValueError('An HTTPS public source is required')
    for attempt in range(1, 4):
        record = {'url': url, 'attempt': attempt}
        try:
            with urlopen(Request(url, headers={'User-Agent': 'InsightPro-research/1.0 (source verification)'}), timeout=60) as r:
                raw = r.read(MAX_BYTES + 1)
                record.update(status=r.status, bytes=len(raw), final_url=r.geturl(), content_type=r.headers.get('Content-Type', ''))
            if len(raw) > MAX_BYTES:
                raise ValueError('Source exceeds 12 MB download cap; choose HTML or a smaller source, never silently truncate')
            record['sha256'] = sha(raw)
            append('web_requests.jsonl', record)
            return raw, record
        except Exception as exc:
            record['error'] = type(exc).__name__ + ': ' + str(exc)[:180]
            append('web_requests.jsonl', record)
            if attempt == 3:
                raise
            time.sleep(attempt * 2)

class TextParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts, self.ignored, self.in_title, self.title = [], 0, False, []
    def handle_starttag(self, tag, attrs):
        if tag in ('script', 'style', 'noscript'): self.ignored += 1
        if tag == 'title': self.in_title = True
        if tag in ('p', 'div', 'section', 'h1', 'h2', 'h3', 'li', 'br', 'tr'): self.parts.append('\n')
    def handle_endtag(self, tag):
        if tag in ('script', 'style', 'noscript') and self.ignored: self.ignored -= 1
        if tag == 'title': self.in_title = False
        if tag in ('p', 'div', 'section', 'h1', 'h2', 'h3', 'li', 'tr'): self.parts.append('\n')
    def handle_data(self, text):
        if self.in_title: self.title.append(text)
        if not self.ignored: self.parts.append(text)

def fetch(url, start=0, chars=18000, find=None):
    cache = OUT / 'reading_cache'
    cache.mkdir(parents=True, exist_ok=True)
    stem = cache / sha(url.encode())
    text_path, meta_path = stem.with_suffix('.txt'), stem.with_suffix('.json')
    if text_path.exists() and meta_path.exists():
        text, meta = text_path.read_text(), json.loads(meta_path.read_text())
        assert sha(text.encode()) == meta['source_text_sha256']
    else:
        raw, meta = download(url)
        if raw.startswith(b'%PDF') or 'application/pdf' in meta['content_type']:
            with tempfile.NamedTemporaryFile(suffix='.pdf') as stream:
                stream.write(raw); stream.flush()
                try:
                    result = subprocess.run(['pdftotext', '-layout', stream.name, '-'], capture_output=True, timeout=90)
                except FileNotFoundError:
                    raise ValueError('PDF text extraction needs pdftotext (poppler-utils), which is not installed; '
                                     'read the HTML page (e.g. arxiv.org/html/<id> or the abstract page) instead, and do not claim fulltext')
                if result.returncode: raise ValueError('PDF text extraction failed; do not claim fulltext')
                text = result.stdout.decode('utf-8', errors='replace')
            source_format, title = 'pdf_text', ''
        else:
            parser = TextParser(); parser.feed(raw.decode('utf-8', errors='replace'))
            text = '\n'.join(re.sub(r'[ \t]+', ' ', s).strip() for s in ''.join(parser.parts).splitlines() if s.strip())
            source_format, title = 'html_text', ''.join(parser.title).strip()
        if not text.strip(): raise ValueError('Source has no readable text')
        meta.update(source_format=source_format, title=title, source_text_sha256=sha(text.encode()), total_chars=len(text))
        text_path.write_text(text); meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + '\n')
    if find:
        matches = [m.start() for m in re.finditer(re.escape(find), text, flags=re.I)]
        if not matches:
            return {'url': url, 'find': find, 'matches': [], 'total_chars': len(text), 'note': 'No exact case-insensitive text match; this is not evidence the paper lacks the concept.'}
        start = max(0, next((i for i in matches if i >= start), matches[0]) - 500)
    start, chars = max(0, start), max(1000, min(18000, chars))
    end = min(len(text), start + chars)
    chunk = text[start:end]
    result = {k: meta[k] for k in ('url', 'final_url', 'content_type', 'source_format', 'title', 'source_text_sha256', 'total_chars')}
    result.update(text=chunk, start_char=start, end_char=end, next_start_char=end if end < len(text) else None,
                  truncated=start > 0 or end < len(text), returned_text_sha256=sha(chunk.encode()),
                  reading_scope='This returned text range only; HTML may be abstract-only. Identify actual sections before claiming fulltext.')
    append('reading_receipts.jsonl', {k: v for k, v in result.items() if k != 'text'})
    return result

ATOM = {'a': 'http://www.w3.org/2005/Atom', 'x': 'http://arxiv.org/schemas/atom'}


def arxiv_query(url):
    # arXiv asks API clients to leave about three seconds between requests.
    stamp = OUT / '.arxiv_last_request'
    try:
        wait = 3.1 - (time.time() - float(stamp.read_text()))
        if wait > 0:
            time.sleep(wait)
    except (OSError, ValueError):
        pass
    try:
        return ET.fromstring(download(url)[0])
    finally:
        OUT.mkdir(parents=True, exist_ok=True); stamp.write_text(str(time.time()))


def arxiv(query, limit, sort):
    # Every word or "quoted phrase" must match (AND across all fields). A query that already uses arXiv field syntax
    # (ti:, abs:, AND, OR) is passed as is.
    raw = bool(re.search(r'\b(ti|abs|au|all|cat):|\bAND\b|\bOR\b', query))
    q = query if raw else ' AND '.join(f'all:{t}' for t in re.findall(r'"[^"]+"|\S+', query))
    url = 'https://export.arxiv.org/api/query?' + urlencode({'search_query': q, 'start': 0, 'max_results': limit,
                                                            'sortBy': 'submittedDate' if sort == 'date' else 'relevance', 'sortOrder': 'descending'})
    root = arxiv_query(url)
    text = lambda e, p: ' '.join((e.findtext(p, '', ATOM) or '').split())
    rows = [{'title': text(e, 'a:title'), 'url': text(e, 'a:id'), 'published': text(e, 'a:published')[:10],
             'updated': text(e, 'a:updated')[:10], 'authors': [text(a, 'a:name') for a in e.findall('a:author', ATOM)][:6],
             'comment': text(e, 'x:comment'), 'journal_ref': text(e, 'x:journal_ref'), 'abstract': text(e, 'a:summary')[:1500]}
            for e in root.findall('a:entry', ATOM)]
    total = root.findtext('{http://a9.com/-/spec/opensearch/1.1/}totalResults')
    if not rows:
        total = f'{total}: no paper contains every term. Use two to four specific terms or a "quoted phrase", or arXiv syntax such as abs:"..." AND abs:"...".'
    return url, rows, total


def openalex(query, limit, sort):
    params = {'search': query, 'per-page': limit}
    if sort == 'date':
        params['sort'] = 'publication_date:desc'
    url = OPENALEX + '/works?' + urlencode(params)
    data = json.loads(download(url)[0]); rows = []
    for x in data.get('results', []):
        inv = x.get('abstract_inverted_index') or {}
        words = sorted((i, w) for w, idx in inv.items() for i in idx)
        loc = x.get('primary_location') or {}
        rows.append({'title': x.get('display_name'), 'doi': x.get('doi'), 'url': loc.get('landing_page_url') or x.get('id'),
                     'published': x.get('publication_date'), 'type': x.get('type'),
                     'venue': ((loc.get('source') or {}).get('display_name')), 'abstract': ' '.join(w for _, w in words)[:1500]})
    return url, rows, data.get('meta', {}).get('count')


def norm(t):
    return re.sub(r'[^a-z0-9]', '', (t or '').lower())


def citing_openalex(ref, limit):
    m = re.match(r'(?i)^(?:arxiv:)?(\d{4}\.\d{4,5})(?:v\d+)?$', ref)
    d = re.match(r'(?i)^(?:doi:|https?://doi\.org/)?(10\.\d{4,9}/\S+)$', ref)
    if m or d:
        work = json.loads(download(OPENALEX + '/works/doi:' + ('10.48550/arxiv.' + m.group(1) if m else d.group(1)))[0])
    else:
        hits = json.loads(download(OPENALEX + '/works?' + urlencode({'search': ref, 'per-page': 5}))[0]).get('results', [])
        exact = [h for h in hits if norm(h.get('display_name')) == norm(ref)]
        if not exact:
            raise LookupError('No OpenAlex work with exactly this title; pass the arXiv id or DOI instead')
        work = exact[0]
    url = OPENALEX + '/works?' + urlencode({'filter': 'cites:' + work['id'].rsplit('/', 1)[-1],
                                                         'sort': 'publication_date:desc', 'per-page': limit})
    data = json.loads(download(url)[0]); rows = []
    for x in data.get('results', []):
        inv = x.get('abstract_inverted_index') or {}
        loc = x.get('primary_location') or {}
        rows.append({'title': x.get('display_name'), 'doi': x.get('doi'), 'url': loc.get('landing_page_url') or x.get('id'),
                     'published': x.get('publication_date'), 'venue': (loc.get('source') or {}).get('display_name'),
                     'abstract': ' '.join(w for _, w in sorted((i, w) for w, idx in inv.items() for i in idx))[:1200]})
    return {'title': work.get('display_name'), 'published': work.get('publication_date'), 'cited_by_count': work.get('cited_by_count')}, url, data.get('meta', {}).get('count'), rows


def citing_s2(ref, limit):
    m = re.match(r'(?i)^(?:arxiv:)?(\d{4}\.\d{4,5})(?:v\d+)?$', ref)
    d = re.match(r'(?i)^(?:doi:|https?://doi\.org/)?(10\.\d{4,9}/\S+)$', ref)
    base = 'https://api.semanticscholar.org/graph/v1/paper/'
    if m or d:
        key = 'arXiv:' + m.group(1) if m else 'DOI:' + d.group(1)
    else:
        found = json.loads(download(base + 'search/match?' + urlencode({'query': ref, 'fields': 'title'}))[0]).get('data', [])
        if not found or norm(found[0].get('title')) != norm(ref):
            raise LookupError('No Semantic Scholar paper with exactly this title; pass the arXiv id or DOI instead')
        key = found[0]['paperId']
    work = json.loads(download(base + key + '?' + urlencode({'fields': 'title,publicationDate,citationCount'}))[0])
    url = base + key + '/citations?' + urlencode({'fields': 'title,publicationDate,venue,externalIds,abstract', 'limit': 100})
    rows = []
    for c in json.loads(download(url)[0]).get('data', []):
        x = c.get('citingPaper') or {}
        ids = x.get('externalIds') or {}
        rows.append({'title': x.get('title'), 'published': x.get('publicationDate'), 'venue': x.get('venue'),
                     'url': 'https://arxiv.org/abs/' + ids['ArXiv'] if ids.get('ArXiv') else ('https://doi.org/' + ids['DOI'] if ids.get('DOI') else None),
                     'abstract': (x.get('abstract') or '')[:1200]})
    rows.sort(key=lambda r: r['published'] or '', reverse=True)
    return {'title': work.get('title'), 'published': work.get('publicationDate'), 'cited_by_count': work.get('citationCount')}, url, len(rows), rows[:limit]


def citing(ref, limit):
    """Later work that cites a paper, newest first: OpenAlex, then Semantic Scholar if OpenAlex fails."""
    limit, errors = max(1, min(25, limit)), []
    for name, fn in (('openalex', citing_openalex), ('semanticscholar', citing_s2)):
        try:
            work, url, total, rows = fn(ref.strip(), limit)
            return {'cited_paper': work, 'source': name, 'url': url, 'total_citing': total, 'papers': rows, 'errors_before': errors,
                    'limitation': 'Citation indexes lag new preprints by weeks and miss uncited follow-ups; also search for the idea itself.'}
        except Exception as exc:
            errors.append(f'{name}: {type(exc).__name__}: {str(exc)[:160]}')
    raise RuntimeError('; '.join(errors))


def search(query, source, limit, sort='relevance'):
    limit = max(1, min(12, limit))
    if source in ('arxiv', 'openalex'):
        url, rows, total = (arxiv if source == 'arxiv' else openalex)(query, limit, sort)
        return {'query': query, 'source': source, 'sort': sort, 'url': url, 'total': total, 'papers': rows,
                'limitation': 'Index search, not exhaustive; read the abstract or full text of each candidate before judging overlap.'}
    if source == 'crossref':
        url = 'https://api.crossref.org/works?' + urlencode({'query.bibliographic': query, 'rows': limit})
        data = json.loads(download(url)[0])['message']
        rows = [{'title': ' / '.join(x.get('title', [])), 'doi': x.get('DOI'), 'url': x.get('URL'),
                 'published': x.get('published'), 'links': x.get('link', [])} for x in data.get('items', [])]
        total = data.get('total-results')
    else:
        url = 'https://api.datacite.org/dois?' + urlencode({'query': query, 'page[size]': limit})
        data = json.loads(download(url)[0]); rows = []
        for item in data.get('data', []):
            x = item['attributes']
            rows.append({'title': ' / '.join(t['title'] for t in x.get('titles', [])), 'doi': x.get('doi'),
                         'url': x.get('url'), 'year': x.get('publicationYear'),
                         'description': ' '.join(t['description'] for t in x.get('descriptions', []))[:1500]})
        total = data.get('meta', {}).get('total')
    return {'query': query, 'url': url, 'total': total, 'papers': rows,
            'limitation': 'Scholarly index search, not exhaustive web search; open original sources and use synonyms.'}

def main():
    ap = argparse.ArgumentParser(description=__doc__); sub = ap.add_subparsers(dest='command', required=True)
    q = sub.add_parser('search'); q.add_argument('query'); q.add_argument('--source', choices=['arxiv', 'openalex', 'crossref', 'datacite'], default='arxiv'); q.add_argument('--sort', choices=['relevance', 'date'], default='relevance', help='date: newest first (arxiv, openalex)'); q.add_argument('--limit', type=int, default=8)
    c = sub.add_parser('citing', help='later papers citing a paper, newest first'); c.add_argument('ref', help='arXiv id, DOI or exact full title'); c.add_argument('--limit', type=int, default=12)
    f = sub.add_parser('fetch'); f.add_argument('url'); f.add_argument('--start', type=int, default=0); f.add_argument('--chars', type=int, default=18000); f.add_argument('--find')
    args = ap.parse_args()
    try:
        if args.command == 'search':
            result = search(args.query, args.source, args.limit, args.sort)
        elif args.command == 'citing':
            result = citing(args.ref, args.limit)
        else:
            result = fetch(args.url, args.start, args.chars, args.find)
    except Exception as exc:
        limited = '429' in str(exc)
        print(json.dumps({'error': type(exc).__name__ + ': ' + str(exc)[:300],
                          'advice': ('This service is rate-limiting requests. ' if limited else '') +
                                    ('Retry later, and meanwhile search arXiv for the paper\'s key terms with --sort date. ' if args.command == 'citing' else 'Try another --source or retry later. ') +
                                    'Record the failure in SEARCH_LOG.md; a failed search is not evidence that no related work exists.'},
                         ensure_ascii=False, indent=2))
        raise SystemExit(1)
    print(json.dumps(result, ensure_ascii=False, indent=2))

if __name__ == '__main__': main()
