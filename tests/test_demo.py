"""Wire-level HTTP handler tests without sockets/bind or a model download."""
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]


class FakeSocket:
    def __init__(self, value):
        self.reader = io.BytesIO(value)
        self.output = io.BytesIO()
    def makefile(self, mode, *args):
        return self.reader
    def sendall(self, data):
        self.output.write(data)
    def settimeout(self, value):
        pass


class FakeSession:
    metadata = dict(condition='with_context', max_length=128, resolved_revision='test')
    def predict(self, instruction, context='', explain=False):
        if context == 'TOO LONG':
            raise ValueError('input exceeds training length; shorten instruction/context rather than silently truncating')
        return dict(prediction='clear', probabilities={'clear': .8, 'ambiguous': .1, 'incomplete': .1},
                    context_used=True, candidate_span=None, warning='Uncalibrated')


class DemoTests(unittest.TestCase):
    def setUp(self):
        from entre_lineas.demo import DemoApplication
        self.tmp = tempfile.TemporaryDirectory(prefix='entre-lineas-demo-test-', dir='/private/tmp')
        self.addCleanup(self.tmp.cleanup)
        self.app = DemoApplication(FakeSession(), root=Path(self.tmp.name))

    def request(self, method='GET', path='/api/status', payload=None, host='127.0.0.1:8765', origin=None, content_type='application/json'):
        from entre_lineas.demo import DemoHandler
        body = json.dumps(payload).encode() if payload is not None else b''
        headers = [f'{method} {path} HTTP/1.1', f'Host: {host}']
        if origin is not None:
            headers.append(f'Origin: {origin}')
        if method == 'POST':
            headers += [f'Content-Length: {len(body)}', f'Content-Type: {content_type}']
        socket = FakeSocket(('\r\n'.join(headers)+'\r\n\r\n').encode()+body)
        DemoHandler(socket, ('127.0.0.1', 50000), SimpleNamespace(server_port=8765, application=self.app))
        header, value = socket.output.getvalue().split(b'\r\n\r\n', 1)
        return int(header.split(b' ')[1]), header.decode(), json.loads(value)

    def test_status_has_security_headers_and_no_file_paths(self):
        status, headers, body = self.request()
        self.assertEqual(status, 200)
        self.assertIn('Content-Security-Policy:', headers)
        self.assertIn('X-Content-Type-Options: nosniff', headers)
        self.assertTrue(body['model_ready'])
        self.assertNotIn(self.tmp.name, json.dumps(body))

    def test_unrelated_checkpoint_does_not_borrow_recorded_metrics(self):
        target = Path(self.tmp.name)/'results/experiment'
        target.mkdir(parents=True)
        data = dict(bert={'with_context': {'test': {'macro_f1': .9}},
                          'without_context': {'test': {'macro_f1': .2}}},
                    baseline={'with_context': {'macro_f1': .5}})
        (target/'summary.json').write_text(json.dumps(data))
        self.assertIsNone(self.app.status()['metrics'])

    def test_cross_site_requests_and_foreign_hosts_rejected(self):
        for kwargs in [dict(host='evil.example:8765'), dict(origin='https://evil.example'), dict(origin='null')]:
            self.assertEqual(self.request(**kwargs)[0], 403)

    def test_two_contexts_use_same_instruction_and_return_real_results(self):
        status, _, body = self.request('POST', '/api/analyze', {'instruction': 'Compare.', 'context_a': 'A', 'context_b': 'B', 'explain': False}, origin='http://127.0.0.1:8765')
        self.assertEqual(status, 200)
        self.assertEqual(len(body['results']), 2)
        self.assertFalse(body['partial'])

    def test_schema_limits_json_and_unknown_keys(self):
        cases = [{'instruction': ''}, {'instruction': 4}, {'instruction': 'A', 'unknown': True},
                 {'instruction': 'A', 'explain': 'yes'}, {'instruction': 'a'*3000}]
        for payload in cases:
            self.assertEqual(self.request('POST', '/api/analyze', payload)[0], 400)
        self.assertEqual(self.request('POST', '/api/analyze', {'instruction': 'A'}, content_type='text/plain')[0], 415)
        self.assertEqual(self.request('POST', '/api/analyze', {'instruction': 'A', 'context_a': 'á'*10000})[0], 413)

    def test_busy_and_partial_result_states(self):
        self.app.lock.acquire()
        try:
            self.assertEqual(self.request('POST', '/api/analyze', {'instruction': 'A'})[0], 503)
        finally:
            self.app.lock.release()
        status, _, body = self.request('POST', '/api/analyze', {'instruction': 'A', 'context_a': 'A', 'context_b': 'TOO LONG'})
        self.assertEqual(status, 200)
        self.assertTrue(body['partial'])
        self.assertIn('result', body['results'][0])
        self.assertIn('error', body['results'][1])

    def test_private_routes_and_traversal_never_serve_files(self):
        for path in ['/data/corpus.jsonl', '/../README.md', '/%2e%2e/README.md', '/.cache/config', '/results/experiment/with_context/checkpoint/model.safetensors']:
            self.assertEqual(self.request(path=path)[0], 404)

    def test_serve_help_is_explicitly_loopback(self):
        r = subprocess.run([sys.executable, '-m', 'entre_lineas', 'serve', '--help'], cwd=ROOT, text=True, capture_output=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn('127.0.0.1', r.stdout)
        self.assertNotIn('--host', r.stdout)


if __name__ == '__main__':
    unittest.main()
