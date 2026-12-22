"""Local-only research demonstration. Never deploy this stdlib server publicly."""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
MAX_BODY = 16_384
CSP = "default-src 'self'; script-src 'self'; style-src 'self'; font-src 'self'; img-src 'self' data:; connect-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'none'"


class DemoError(ValueError):
    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = status


class DemoApplication:
    def __init__(self, session, root=ROOT):
        if session.metadata.get('condition') != 'with_context':
            raise ValueError('The demo requires a contextual checkpoint.')
        self.session = session
        self.root = Path(root)
        self.lock = threading.Lock()

    def status(self):
        payload = dict(model_ready=True, max_length=self.session.metadata['max_length'],
                       model_revision=self.session.metadata.get('resolved_revision'),
                       warning='Constructed-corpus research prototype. Scores are uncalibrated; human review is required.',
                       metrics=None, examples=[])
        summary = self.root/'results/experiment/summary.json'
        corpus = self.root/'data/corpus.jsonl'
        try:
            data = json.loads(summary.read_text(encoding='utf-8'))
            if data['bert']['with_context'] != self.session.metadata:
                raise ValueError('Recorded metrics describe a different checkpoint.')
            payload['metrics'] = dict(test_examples=60, scenario_groups=10,
                with_context=data['bert']['with_context']['test']['macro_f1'],
                without_context=data['bert']['without_context']['test']['macro_f1'],
                lexical=data['baseline']['with_context']['macro_f1'])
        except (OSError, ValueError, KeyError, TypeError):
            pass
        try:
            rows = [json.loads(line) for line in corpus.read_text(encoding='utf-8').splitlines() if line.strip()]
            groups = sorted({r['group_id'] for r in rows if r['split'] == 'test'})
            chosen = groups[:2]
            if 'S002' in groups:
                chosen = [next((g for g in groups if g != 'S002'), 'S002'), 'S002']
            for group in dict.fromkeys(chosen):
                related = [r for r in rows if r['group_id'] == group]
                primary = next(r for r in related if r['label'] == 'ambiguous')
                resolved = next(r for r in related if r['label'] == 'clear' and r['instruction'] == primary['instruction'])
                payload['examples'].append(dict(id=group, title='Observed failure case' if group == 'S002' else 'Context contrast',
                    instruction=primary['instruction'], context_a=primary['context'], context_b=resolved['context'],
                    reference_a=primary['label'], reference_b=resolved['label'],
                    note='Constructed held-out example. Reference annotations are not independent human ground truth.'))
        except (OSError, ValueError, KeyError, TypeError, StopIteration):
            pass
        return payload

    @staticmethod
    def validate(payload):
        if not isinstance(payload, dict) or set(payload) - {'instruction', 'context_a', 'context_b', 'explain'}:
            raise DemoError('Use only instruction, context_a, context_b and explain fields.')
        instruction = payload.get('instruction')
        if not isinstance(instruction, str) or not instruction.strip() or len(instruction) > 2000:
            raise DemoError('Instruction is required and must contain at most 2,000 characters.')
        for key in ('context_a', 'context_b'):
            value = payload.get(key, '' if key == 'context_a' else None)
            if (key == 'context_a' and not isinstance(value, str)) or (value is not None and (not isinstance(value, str) or len(value) > 4000)):
                raise DemoError('Each context must be text with at most 4,000 characters.')
        if 'explain' in payload and not isinstance(payload['explain'], bool):
            raise DemoError('Explain must be true or false.')
        return payload

    def analyze(self, payload):
        self.validate(payload)
        if not self.lock.acquire(blocking=False):
            raise DemoError('The model is analyzing another request. Try again shortly.', 503)
        try:
            contexts = [('A', payload.get('context_a', ''))]
            if payload.get('context_b') is not None:
                contexts.append(('B', payload['context_b']))
            results = []
            for name, context in contexts:
                try:
                    result = self.session.predict(payload['instruction'], context, payload.get('explain', False))
                    results.append(dict(context=name, result=result))
                except ValueError:
                    results.append(dict(context=name, error='Input exceeds the model length or cannot be interpreted. Shorten this context and retry.'))
                except (OSError, RuntimeError):
                    results.append(dict(context=name, error='Local inference failed. Check the local checkpoint and retry.'))
            if not any('result' in item for item in results):
                raise DemoError(results[0]['error'], 422)
            return dict(results=results, partial=any('error' in item for item in results))
        finally:
            self.lock.release()


class DemoHandler(BaseHTTPRequestHandler):
    server_version = 'EntreLineasDemo'
    sys_version = ''
    timeout = 10

    def log_message(self, format, *args):
        # Do not persist submitted text, headers or request paths.
        pass

    def _guard(self):
        port = self.server.server_port
        hosts = {f'127.0.0.1:{port}', f'localhost:{port}'}
        if port == 80:
            hosts |= {'127.0.0.1', 'localhost'}
        if len(self.headers.get_all('Host', [])) != 1 or len(self.headers.get_all('Origin', [])) > 1:
            raise DemoError('One loopback Host and at most one Origin are required.', 403)
        host = self.headers.get('Host', '').lower()
        origin = self.headers.get('Origin')
        origins = {f'http://{h}' for h in hosts}
        if host not in hosts or (origin is not None and origin not in origins):
            raise DemoError('Only same-origin loopback requests are accepted.', 403)
        parsed = urlsplit(self.path)
        if parsed.scheme or parsed.netloc:
            raise DemoError('Absolute request URLs are not accepted.', 400)
        return parsed.path

    def _send(self, status, value, content_type='application/json; charset=utf-8'):
        body = json.dumps(value, ensure_ascii=False).encode('utf-8') if not isinstance(value, bytes) else value
        self.send_response(status)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Content-Security-Policy', CSP)
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('Referrer-Policy', 'no-referrer')
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Connection', 'close')
        self.end_headers()
        self.wfile.write(body)
        self.close_connection = True

    def do_GET(self):
        try:
            path = self._guard()
            if path == '/api/status':
                self._send(200, self.server.application.status())
                return
            assets = {'/': ('index.html', 'text/html; charset=utf-8'),
                      '/app.css': ('app.css', 'text/css; charset=utf-8'),
                      '/app.js': ('app.js', 'text/javascript; charset=utf-8')}
            if path in assets:
                filename, mime = assets[path]
                source = Path(__file__).parent/'web'/filename
            elif path in {'/fonts/Montserrat-Regular.otf', '/fonts/Montserrat-Bold.otf'}:
                source = self.server.application.root/'report/fonts'/path.rsplit('/', 1)[-1]
                mime = 'font/otf'
            else:
                raise DemoError('This resource is not available.', 404)
            self._send(200, source.read_bytes(), mime)
        except DemoError as exc:
            self._send(exc.status, {'error': str(exc)})
        except OSError:
            self._send(503, {'error': 'A local demo resource is unavailable.'})

    def do_POST(self):
        try:
            if self._guard() != '/api/analyze':
                raise DemoError('This resource is not available.', 404)
            if self.headers.get('Transfer-Encoding') is not None:
                raise DemoError('Transfer encoding is not supported.', 400)
            if self.headers.get('Content-Type', '').split(';')[0].strip().lower() != 'application/json':
                raise DemoError('Send an application/json request.', 415)
            if len(self.headers.get_all('Content-Length', [])) != 1:
                raise DemoError('Exactly one Content-Length is required.', 400)
            try:
                length = int(self.headers.get('Content-Length', ''))
            except ValueError:
                raise DemoError('A valid Content-Length is required.', 400) from None
            if not 0 < length <= MAX_BODY:
                raise DemoError('Request body must be at most 16 KB.', 413)
            raw = self.rfile.read(length)
            if len(raw) != length:
                raise DemoError('The request body was incomplete.', 400)
            try:
                payload = json.loads(raw)
            except (ValueError, UnicodeDecodeError):
                raise DemoError('The request body must be valid UTF-8 JSON.', 400) from None
            self._send(200, self.server.application.analyze(payload))
        except DemoError as exc:
            self._send(exc.status, {'error': str(exc)})
        except (OSError, TimeoutError):
            self._send(408, {'error': 'The request could not be read. Retry with a smaller input.'})

    def do_OPTIONS(self):
        self._send(403, {'error': 'Cross-origin requests are not supported.'})


class DemoServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def handle_error(self, request, client_address):
        # Do not expose request text or filesystem paths in server tracebacks.
        import sys
        print('A local demo request could not be completed.', file=sys.stderr)


def serve_demo(checkpoint, port=8765, device='cpu'):
    from .ml import InferenceSession
    application = DemoApplication(InferenceSession(checkpoint, device))
    with DemoServer(('127.0.0.1', port), DemoHandler) as server:
        server.application = application
        print(f'Entre líneas local research demo: http://127.0.0.1:{port}', flush=True)
        print('Local-only prototype; no submitted text is saved. Press Ctrl+C to stop.', flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print('\nLocal demo stopped.', flush=True)
